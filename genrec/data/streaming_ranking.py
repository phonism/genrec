"""Spawn-safe streaming of pre-batched, typed CTR features from Parquet."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from genrec.core.data import partition_rows, ranking_feature_specs
from genrec.data.ranking_columns import ranking_column


class StreamingParquetRankingDataset(IterableDataset):
    """Read an exact global prefix of the input files, with bounded batch memory.

    The iterator yields complete batches. Use DataLoader(batch_size=None).
    Ranks split rows first and workers split whole local batches second. With
    even_batches=True a short rank repeats at most one row for DDP, with a
    validity mask and global row count for exact loss weighting and evaluation.
    """

    def __init__(
        self,
        parquet_paths: Sequence[str | Path],
        feature_map: Any,
        batch_size: int = 4096,
        max_rows: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        validate_vocab: bool = True,
        *,
        even_batches: bool = False,
    ):
        super().__init__()
        if batch_size < 1 or (max_rows is not None and max_rows < 1):
            raise ValueError("batch_size and max_rows must be positive")
        if not 0 <= rank < world_size:
            raise ValueError("rank must satisfy 0 <= rank < world_size")
        if isinstance(parquet_paths, (str, Path)):
            parquet_paths = [parquet_paths]
        self.parquet_paths = [Path(p) for p in parquet_paths]
        if not self.parquet_paths:
            raise ValueError("parquet_paths must be non-empty")
        self.feature_map_path = Path(feature_map) if isinstance(feature_map, (str, Path)) else None
        self.feature_map = (
            json.loads(self.feature_map_path.read_text(encoding="utf-8"))
            if self.feature_map_path is not None
            else feature_map
        )
        self.feature_specs = ranking_feature_specs(self.feature_map)
        self.feature_names = list(self.feature_specs)
        labels = self.feature_map.get("labels", ["label"])
        if len(labels) != 1:
            raise ValueError("CTR streaming currently requires exactly one binary label")
        self.label_name = labels[0]
        self.batch_size = batch_size
        self.max_rows = max_rows
        self.rank = rank
        self.world_size = world_size
        self.validate_vocab = validate_vocab
        self.even_batches = even_batches
        self._groups, self.num_rows = self._index_groups()
        self.start, self.stop = partition_rows(self.num_rows, rank, world_size)
        self.local_rows = self.stop - self.start
        self._slots = math.ceil(self.num_rows / world_size) if even_batches else self.local_rows

    def _index_groups(self):
        """Only metadata crosses worker boundaries. Each worker opens its own files."""
        import pyarrow.parquet as pq

        groups = []
        count = 0
        for path in self.parquet_paths:
            with pq.ParquetFile(path) as parquet:
                for index in range(parquet.num_row_groups):
                    rows = parquet.metadata.row_group(index).num_rows
                    end = count + rows
                    if self.max_rows is not None:
                        end = min(end, self.max_rows)
                    if end > count:
                        groups.append((path, index, count, end))
                    count = end
                    if count == self.max_rows:
                        return groups, count
        return groups, count

    def __len__(self):
        """Number of batches on this rank, independent of the number of loader workers."""
        return math.ceil(self._slots / self.batch_size)

    def _read(self, start, stop):
        import pyarrow.parquet as pq

        columns = self.feature_names + [self.label_name]
        groups = (g for g in self._groups if g[2] < stop and g[3] > start)
        for path, file_groups in groupby(groups, key=itemgetter(0)):
            with pq.ParquetFile(path) as parquet:
                for _, index, lo, hi in file_groups:
                    cursor = lo
                    for batch in parquet.iter_batches(
                        batch_size=self.batch_size,
                        row_groups=[index],
                        columns=columns,
                    ):
                        left, right = max(start, cursor), min(stop, cursor + batch.num_rows, hi)
                        if left < right:
                            yield batch.slice(left - cursor, right - left)
                        cursor += batch.num_rows
                        if cursor >= min(stop, hi):
                            break

    def _convert(self, chunks):
        def column(name, spec=None):
            arrays = [
                ranking_column(chunk.column(name), name, spec, validate_vocab=self.validate_vocab)
                for chunk in chunks
            ]
            # Arrow views may be read-only. Give torch writable storage.
            return torch.from_numpy(
                arrays[0].copy() if len(arrays) == 1 else np.concatenate(arrays)
            )

        features = {name: column(name, spec) for name, spec in self.feature_specs.items()}
        return {"features": features, "labels": column(self.label_name)}

    def _records(self, start, stop):
        last = None
        for last in self._read(start, min(stop, self.stop)):
            yield last
        if stop > self.stop:
            # Only the padding slot is repeated, including when rows < ranks.
            if last is None:
                yield from self._read(0, 1)
            else:
                yield last.slice(last.num_rows - 1, 1)

    def __iter__(self):
        worker = get_worker_info()
        first, last = (
            (0, len(self))
            if worker is None
            else partition_rows(len(self), worker.id, worker.num_workers)
        )
        if first == last:
            return
        local = first * self.batch_size
        limit = min(last * self.batch_size, self._slots)
        start, stop = self.start + local, self.start + limit
        pending = []
        count = 0
        for record in self._records(start, stop):
            offset = 0
            while offset < record.num_rows:
                take = min(record.num_rows - offset, self.batch_size - count)
                pending.append(record.slice(offset, take))
                offset += take
                count += take
                if count == self.batch_size or local + count == limit:
                    batch = self._convert(pending)
                    if self.even_batches:
                        batch["valid_rows"] = torch.arange(local, local + count) < self.local_rows
                        # Every rank has consumed exactly `local` real rows before this
                        # batch. Only the last one can contain a padding slot.
                        batch["global_rows"] = min(
                            count * self.world_size, self.num_rows - local * self.world_size
                        )
                    yield batch
                    local += count
                    pending = []
                    count = 0
        if local != limit:
            raise RuntimeError("Parquet row count changed after the streaming index was built")
