"""Canonical data contracts, leakage-free splitting, and streaming ranking readers.

This module decouples raw data/splitting from model-specific adapters:
- ``split_interactions`` produces explicit train/valid/test samples without
  relying on trailing placeholder hacks.
- ``CanonicalSequenceDataset`` adapts any user interaction history to sequential
  or semantic-ID models with an optional pluggable ``ItemTokenizer``.
- ``ranking_feature_specs`` parses tabular ranking schemas (keeping the data
  layer free of imports from ``genrec.models``).
- ``StreamingParquetRankingDataset`` streams large Parquet files without loading
  them into RAM and keeps categorical IDs in ``int64`` (avoiding float32
  precision truncation above 2**24).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from genrec.data.evaluation_protocol import (
    ProtocolInfo,
    ProtocolSequences,
    TimedInteraction,
    prepare_protocol_sequences,
)

# ---------------------------------------------------------------------------
# Tabular / CTR feature schema (shared by data and ranking models)
# ---------------------------------------------------------------------------

FLOAT32_MAX_EXACT_INT = 1 << 24  # 16,777,216


def ranking_feature_specs(feature_map: Any) -> Dict[str, Dict[str, Any]]:
    """Parse and validate an ordered feature_map for tabular CTR models."""
    if isinstance(feature_map, (str, Path)):
        feature_map = json.loads(Path(feature_map).read_text(encoding="utf-8"))
    features = feature_map.get("features", feature_map)
    if isinstance(features, list):
        features = {name: spec for field in features for name, spec in field.items()}
    if not isinstance(features, Mapping) or not features:
        raise ValueError("feature_map must contain ordered numeric/categorical fields")
    for name, spec in features.items():
        if spec["type"] not in {"numeric", "categorical"}:
            raise ValueError(f"Unsupported ranking feature {name}: {spec['type']}")
    return dict(features)


# ---------------------------------------------------------------------------
# Canonical sequential interactions & explicit leakage-free splitting
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SequenceSample:
    """Explicit sequence sample with separated history and target."""

    user_id: str
    history: Tuple[int, ...]
    target: int
    timestamps: Optional[Tuple[int, ...]] = None
    target_timestamp: Optional[int] = None


@dataclass(frozen=True)
class SequenceSplitResult:
    """Materialized train/valid/test splits from ``split_interactions``."""

    train: List[SequenceSample]
    valid: List[SequenceSample]
    test: List[SequenceSample]
    info: ProtocolInfo


def _make_sample(user_id: str, events: Sequence[TimedInteraction]) -> SequenceSample:
    history_events = events[:-1]
    target_ts, target_item = events[-1]
    return SequenceSample(
        user_id=user_id,
        history=tuple(int(item) for _, item in history_events),
        target=int(target_item),
        timestamps=tuple(int(ts) for ts, _ in history_events),
        target_timestamp=int(target_ts),
    )


def samples_for_split(sequences: ProtocolSequences, split: str) -> List[SequenceSample]:
    """Make one supervised example per eligible user from actual events."""
    return [
        _make_sample(str(uid), events)
        for uid, events in sequences.prefixes(split)
        if len(events) >= 2
    ]


def split_interactions(
    user_sequences: Mapping[str, Sequence[TimedInteraction]],
    protocol: str = "leave_one_out",
    min_seq_len: int = 5,
    temporal_train_ratio: float = 0.8,
    temporal_valid_ratio: float = 0.1,
) -> SequenceSplitResult:
    """Split chronological user interactions into explicit train/valid/test sets.

    Unlike legacy placeholder-padding adapters, every returned sample contains
    its exact ``history`` and ``target`` with no dummy trailing copies.
    """
    sequences = prepare_protocol_sequences(
        user_sequences, protocol, min_seq_len, temporal_train_ratio, temporal_valid_ratio
    )
    train = samples_for_split(sequences, "train")
    valid = samples_for_split(sequences, "valid")
    test = samples_for_split(sequences, "test")
    info = sequences.split_info(len(test)) if protocol == "global_temporal" else sequences.info
    return SequenceSplitResult(train=train, valid=valid, test=test, info=info)


class CanonicalSequenceDataset:
    """Model-agnostic sequence dataset backed by explicit ``SequenceSample`` rows.

    Optionally accepts an item-ID-to-semantic-ID lookup table (e.g. produced by
    any ``ItemTokenizer``) so the exact same dataset feeds both ID-based models
    (SASRec/HSTU/FuXi) and semantic-ID generative models (TIGER/LCRec/OneRec).
    """

    def __init__(
        self,
        samples: Sequence[SequenceSample],
        max_seq_len: int = 50,
        item_to_sem_ids: Optional[Mapping[int, Sequence[int]]] = None,
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")
        self.samples = list(samples)
        self.max_seq_len = max_seq_len
        self.item_to_sem_ids = item_to_sem_ids
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        history = list(sample.history[-self.max_seq_len :])
        row: Dict[str, Any] = {
            "user_id": sample.user_id,
            "history": history,
            "target": sample.target,
        }
        if sample.timestamps is not None:
            row["timestamps"] = list(sample.timestamps[-self.max_seq_len :])
            row["target_timestamp"] = sample.target_timestamp
        if self.item_to_sem_ids is not None:
            row["history_sem_ids"] = [list(self.item_to_sem_ids[i]) for i in history]
            row["target_sem_ids"] = list(self.item_to_sem_ids[sample.target])
        if self.transform is not None:
            return self.transform(row)
        return row


# ---------------------------------------------------------------------------
# Industrial streaming Parquet dataset for CTR / ranking models
# ---------------------------------------------------------------------------

def partition_rows(total: int, index: int, parts: int):
    """Return one balanced, half-open interval of [0, total)."""
    width, extra = divmod(total, parts)
    start = index * width + min(index, extra)
    return start, start + width + int(index < extra)


def __getattr__(name: str):
    if name == "StreamingParquetRankingDataset":
        from genrec.data.streaming_ranking import StreamingParquetRankingDataset
        globals()[name] = StreamingParquetRankingDataset
        return StreamingParquetRankingDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
