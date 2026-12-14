"""Training-vocabulary encoded Criteo parquet data for GenRec CTR training.

Reads the frozen feature_map.json and split parquet files from preprocessing;
never fits vocabulary or normalization on validation/test. FuxiCTR is not a
runtime dependency. Use the existing native preparation entry to reproduce
the public Criteo_x1 encoding and retain its data-manifest.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from genrec.core.data import FLOAT32_MAX_EXACT_INT, ranking_feature_specs
from genrec.data.ranking_columns import ranking_column


class CriteoRankingDataset(Dataset):
    def __init__(self, data_folder, phase="train", max_rows=None):
        import pyarrow as pa
        import pyarrow.parquet as pq

        if phase not in {"train", "valid", "test"}:
            raise ValueError("phase must be train, valid or test")
        if max_rows is not None and max_rows < 1:
            raise ValueError("max_rows must be positive")
        root = Path(data_folder)
        self.feature_map_path = root / "feature_map.json"
        self.feature_map = json.loads(self.feature_map_path.read_text())
        self.feature_specs = ranking_feature_specs(self.feature_map)
        self.feature_names = list(self.feature_specs)
        labels = self.feature_map.get("labels", ["label"])
        if len(labels) != 1:
            raise ValueError("CTR currently requires exactly one binary label")
        self.label_name = labels[0]
        self.parquet_path = root / f"{phase}.parquet"
        columns = self.feature_names + [self.label_name]
        for name, spec in self.feature_specs.items():
            if spec["type"] == "categorical" and spec["vocab_size"] > FLOAT32_MAX_EXACT_INT:
                raise ValueError(
                    f"categorical feature {name} has vocab_size={spec['vocab_size']} > 2**24; "
                    "use train.streaming=True (StreamingParquetRankingDataset) for exact int64 IDs"
                )
        with pq.ParquetFile(self.parquet_path) as parquet:
            if parquet.metadata.num_rows == 0:
                raise ValueError("empty CTR data")
            if max_rows is None:
                table = parquet.read(columns=columns)
            else:
                batches, count = [], 0
                for batch in parquet.iter_batches(batch_size=min(max_rows, 65536), columns=columns):
                    batches.append(batch)
                    count += batch.num_rows
                    if count >= max_rows:
                        break
                table = pa.Table.from_batches(batches).slice(0, max_rows)
        self.features = np.column_stack([
            ranking_column(table[name], name, spec).astype(np.float32, copy=False)
            for name, spec in self.feature_specs.items()
        ])
        self.labels = ranking_column(table[self.label_name], self.label_name)
        self.num_rows = len(self.labels)

    def __len__(self):
        return self.num_rows

    def __getitem__(self, index):
        return {
            "features": torch.from_numpy(self.features[index]),
            "labels": torch.tensor(self.labels[index]),
        }


def ranking_dataset(data_folder, phase, *, streaming=False, batch_size=4096, max_rows=None,
                    rank=0, world_size=1):
    """Build a frozen-schema reader for any phase without opening other splits."""
    if not streaming:
        return CriteoRankingDataset(data_folder, phase, max_rows)
    if phase not in {"train", "valid", "test"}:
        raise ValueError("phase must be train, valid or test")
    if batch_size < world_size or batch_size % world_size:
        raise ValueError("streaming global batch size must be divisible by the number of ranks")
    from genrec.data.streaming_ranking import StreamingParquetRankingDataset

    root = Path(data_folder)
    dataset = StreamingParquetRankingDataset(
        root / f"{phase}.parquet", root / "feature_map.json",
        batch_size=batch_size // world_size, max_rows=max_rows, rank=rank,
        world_size=world_size, even_batches=world_size > 1,
    )
    if not dataset.num_rows:
        raise ValueError("empty CTR data")
    return dataset
