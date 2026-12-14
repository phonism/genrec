"""Shared sequence-splitting protocols for recommendation evaluation."""

import math
from dataclasses import dataclass, replace
from typing import List, Mapping, Sequence, Tuple

TimedInteraction = Tuple[int, int]  # (timestamp, item_id)
TimedUserSequence = Tuple[str, List[TimedInteraction]]


@dataclass(frozen=True)
class ProtocolInfo:
    protocol: str
    train_cutoff: int = 0
    valid_cutoff: int = 0
    users_before: int = 0
    users_after: int = 0


def _quantile_cutoff(sorted_values: Sequence[int], fraction: float) -> int:
    if not sorted_values:
        raise ValueError("cannot compute a temporal cutoff from no interactions")
    index = max(0, min(len(sorted_values) - 1, math.ceil(len(sorted_values) * fraction) - 1))
    return int(sorted_values[index])


@dataclass(frozen=True)
class ProtocolSequences:
    """Chronological events and cutoffs shared by all splits of a dataset.

    Keep single-event training prefixes for popularity counts even when
    they cannot produce a supervised next-item pair.
    """

    users: List[TimedUserSequence]
    info: ProtocolInfo

    def prefixes(self, split: str) -> List[TimedUserSequence]:
        """Return true events ending in the last available training item or held-out target."""
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"unknown data split: {split}")
        if self.info.protocol == "leave_one_out":
            end = {"train": -2, "valid": -1, "test": None}[split]
            return [(uid, seq[:end]) for uid, seq in self.users]

        train_cut, valid_cut = self.info.train_cutoff, self.info.valid_cutoff
        selected = []
        for uid, events in self.users:
            if split == "train":
                prefix = [event for event in events if event[0] <= train_cut]
                if prefix:
                    selected.append((uid, prefix))
                continue
            cutoff = train_cut if split == "valid" else valid_cut
            index = next((i for i, (ts, _) in enumerate(events) if ts > cutoff), None)
            if index is None or index == 0:
                continue
            if split == "valid" and events[index][0] > valid_cut:
                continue
            selected.append((uid, events[:index + 1]))
        return selected

    def split_info(self, count: int) -> ProtocolInfo:
        return replace(self.info, users_after=count)

    def legacy_split(self, split: str) -> Tuple[List[TimedUserSequence], ProtocolInfo]:
        """Compatibility for adapters that still slice off two/one trailing events."""
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"unknown data split: {split}")
        if self.info.protocol == "leave_one_out":
            return self.users, self.info
        selected = self.prefixes(split)
        if not selected:
            raise ValueError(f"global_temporal produced no usable {split} user sequences")
        pad = {"train": 2, "valid": 1, "test": 0}[split]
        if pad:
            selected = [(uid, seq + [seq[-1]] * pad) for uid, seq in selected]
        return selected, self.split_info(len(selected))


def prepare_protocol_sequences(
    user_sequences: Mapping[str, Sequence[TimedInteraction]],
    protocol: str = "leave_one_out",
    min_seq_len: int = 5,
    temporal_train_ratio: float = 0.8,
    temporal_valid_ratio: float = 0.1,
) -> ProtocolSequences:
    """Filter and sort once, before computing temporal cutoffs."""
    if protocol not in {"leave_one_out", "global_temporal"}:
        raise ValueError(f"unknown evaluation protocol: {protocol}; use leave_one_out or global_temporal")
    if not 0 < temporal_train_ratio < 1 or not 0 < temporal_valid_ratio < 1:
        raise ValueError("temporal ratios must lie strictly between 0 and 1")
    if temporal_train_ratio + temporal_valid_ratio >= 1:
        raise ValueError("train + valid temporal ratios must leave a non-empty test fraction")

    users = [
        (uid, sorted(events, key=lambda event: event[0]))
        for uid, events in user_sequences.items() if len(events) >= min_seq_len
    ]
    info = ProtocolInfo(protocol=protocol, users_before=len(users), users_after=len(users))
    if protocol == "global_temporal":
        timestamps = sorted(ts for _, events in users for ts, _ in events)
        train_cutoff = _quantile_cutoff(timestamps, temporal_train_ratio)
        valid_cutoff = _quantile_cutoff(timestamps, temporal_train_ratio + temporal_valid_ratio)
        if valid_cutoff <= train_cutoff:
            raise ValueError("global_temporal cutoffs collapsed to the same timestamp")
        if timestamps[-1] <= valid_cutoff:
            raise ValueError("global_temporal split produced no test-time interactions")
        info = replace(info, train_cutoff=train_cutoff, valid_cutoff=valid_cutoff)
    return ProtocolSequences(users, info)


def select_protocol_sequences(
    user_sequences: Mapping[str, Sequence[TimedInteraction]],
    split: str,
    protocol: str = "leave_one_out",
    min_seq_len: int = 5,
    temporal_train_ratio: float = 0.8,
    temporal_valid_ratio: float = 0.1,
) -> Tuple[List[TimedUserSequence], ProtocolInfo]:
    """Compatibility entry point for legacy leave-one-out sample builders."""
    return prepare_protocol_sequences(
        user_sequences, protocol, min_seq_len, temporal_train_ratio, temporal_valid_ratio
    ).legacy_split(split)
