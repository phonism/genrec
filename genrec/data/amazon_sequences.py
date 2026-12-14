"""Per-run Amazon split views. Catalog artifacts never live in a process-global cache."""

from __future__ import annotations

import os
from collections import Counter
from copy import copy
from functools import cached_property

import torch
from torch.utils.data import Dataset

from genrec.core.data import CanonicalSequenceDataset, samples_for_split
from genrec.data.amazon_records import DATASET_CONFIGS, parse_gzip_json
from genrec.data.evaluation_protocol import prepare_protocol_sequences


class AmazonSequenceViews:
    """Share sorted reviews and read-only item data, rebuilding only split-specific samples."""

    item_id_start = 0
    min_seq_len = 5

    def _read_interactions(self, *, min_user_events=None):
        path = os.path.join(self.root, "raw", self.split, DATASET_CONFIGS[self.split]["reviews"])
        users = {}
        self.item_id_mapping = {}
        for review in parse_gzip_json(path):
            asin = review.get("asin")
            uid = review.get("reviewerID")
            # Zero-based catalogs must match the item-embedding order, even for a missing user.
            if not asin or (not uid and self.item_id_start):
                continue
            item = self.item_id_mapping.setdefault(
                asin, len(self.item_id_mapping) + self.item_id_start
            )
            if uid:
                users.setdefault(uid, []).append((review.get("unixReviewTime", 0), item))

        self.num_items = len(self.item_id_mapping)
        self.interactions = prepare_protocol_sequences(
            users,
            self.evaluation_protocol,
            self.min_seq_len if min_user_events is None else min_user_events,
            self.temporal_train_ratio,
            self.temporal_valid_ratio,
        )

    @cached_property
    def sequences(self):
        """Legacy inspection API for scripts expecting full histories and held-out suffixes."""
        selected, _ = self.interactions.legacy_split(self.train_test_split)
        if getattr(self, "with_timestamps", False):
            return [([item for _, item in seq], [ts for ts, _ in seq]) for _, seq in selected]
        return [[item for _, item in seq] for _, seq in selected]

    def _build_split(self):
        selected = self.interactions.prefixes(self.train_test_split)
        if not selected and self.evaluation_protocol == "global_temporal":
            raise ValueError(
                f"global_temporal produced no usable {self.train_test_split} user sequences"
            )
        self.protocol_info = self.interactions.split_info(len(selected))
        self.user_ids = [uid for uid, _ in selected]
        self.visible_sequences = [[item for _, item in seq] for _, seq in selected]
        self._generate_samples()

    def training_sequences(self):
        """All training events, including singletons which cannot form a next-item pair."""
        if self.train_test_split == "train" and hasattr(self, "visible_sequences"):
            return self.visible_sequences
        return [[item for _, item in seq] for _, seq in self.interactions.prefixes("train")]

    def last_transitions(self, max_length):
        """Yield a user ID, bounded history, and target from the split-visible prefix."""
        for uid, seq in zip(self.user_ids, self.visible_sequences):
            if len(seq) >= 2:
                yield uid, seq[-max_length - 1 : -1], seq[-1]

    def for_split(self, phase):
        """Construct an independent sample list, retaining the catalog of this run only."""
        view = copy(self)
        view.__dict__.pop("sequences", None)
        view.train_test_split = phase
        view._build_split()
        return view


class AmazonPromptDataset(AmazonSequenceViews, Dataset):
    """Shared SID formatting and held-out queries for LCRec and OneRec SFT."""

    evaluation_task: str
    history_sep: str
    add_prefix: bool

    def _training_examples(self):
        raise NotImplementedError

    def _generate_samples(self):
        if self.train_test_split == "train":
            self.samples = list(self._training_examples())
        elif getattr(self, "eval_prompts", None) is not None:
            self.samples = list(self.eval_prompts.samples(self, self.evaluation_task))
        else:
            self.samples = [
                {"task": self.evaluation_task, "history": history, "target": target}
                for _, history, target in self.last_transitions(self.max_seq_len)
            ]
        counts = Counter(sample["task"] for sample in self.samples)
        print(
            f"Generated {len(self.samples)} {type(self).__name__} samples for {self.train_test_split}"
        )
        print(f"Task distribution: {dict(counts)}")

    @staticmethod
    def _sem_ids_to_tokens(sem_ids):
        return "".join(f"<C{c}_{code}>" for c, code in enumerate(sem_ids))

    def _history_to_tokens(self, history):
        tokens = []
        for index, item in enumerate(history, start=1):
            sid = (
                self._sem_ids_to_tokens(self.sem_ids_list[item])
                if item < len(self.sem_ids_list)
                else "<UNK>"
            )
            tokens.append(f"{index}. {sid}" if self.add_prefix else sid)
        return self.history_sep.join(tokens)

    @property
    def max_seq_len(self):
        return self._max_seq_len

    def __len__(self):
        return len(self.samples)


class AmazonNextItemDataset(AmazonSequenceViews, CanonicalSequenceDataset, Dataset):
    """One-based item IDs for next-item baselines with optional event timestamps."""

    item_id_start = 1
    with_timestamps = False

    def __init__(
        self,
        root: str = "dataset/amazon",
        split: str = "beauty",
        train_test_split: str = "train",
        max_seq_len: int = 50,
        min_seq_len: int = 5,
        evaluation_protocol: str = "leave_one_out",
        temporal_train_ratio: float = 0.8,
        temporal_valid_ratio: float = 0.1,
    ):
        self.root = root
        self.split = split.lower()
        self.train_test_split = train_test_split
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.evaluation_protocol = evaluation_protocol
        self.temporal_train_ratio = temporal_train_ratio
        self.temporal_valid_ratio = temporal_valid_ratio
        self._read_interactions()
        self._build_split()

    def _build_split(self):
        samples = samples_for_split(self.interactions, self.train_test_split)
        if not samples and self.evaluation_protocol == "global_temporal":
            raise ValueError(f"global_temporal produced no usable {self.train_test_split} samples")
        self.protocol_info = self.interactions.split_info(len(samples))
        CanonicalSequenceDataset.__init__(self, samples, self.max_seq_len)

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        row = {"history": sample["history"], "target": sample["target"]}
        if self.with_timestamps:
            row["timestamps"] = sample["timestamps"]
        return row


def collate_next_items(batch, max_seq_len, *, training, timestamps=False, legacy_padding=False):
    """Shift real events before padding, so padding never predicts the first item."""
    if not batch or max_seq_len < 1 or any(not row["history"] for row in batch):
        raise ValueError("next-item batches require non-empty histories and positive max_seq_len")
    length = min(max(len(row["history"]) for row in batch), max_seq_len)
    inputs, targets, times = [], [], []
    for row in batch:
        history = list(row["history"][-length:])
        padding = [0] * (length - len(history))
        inputs.append(padding + history)
        if training:
            labels = padding + history[1:] + [row["target"]]
            if legacy_padding and padding:
                labels[len(padding) - 1] = history[0]
            targets.append(labels)
        else:
            targets.append(row["target"])
        if timestamps:
            if len(row["timestamps"]) != len(row["history"]):
                raise ValueError("timestamps must be aligned with history")
            times.append(padding + list(row["timestamps"][-length:]))
    result = {
        "input_ids": torch.tensor(inputs, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
    }
    if timestamps:
        result["timestamps"] = torch.tensor(times, dtype=torch.long)
    return result
