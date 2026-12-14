"""
Evaluation metrics for recommendation.
"""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from genrec.core.evaluation import TopKEvaluator

if TYPE_CHECKING:
    import torch


class SemanticIdItemMapper:
    """Resolve generated semantic IDs to deployable item IDs.

    A semantic-ID tuple is not necessarily unique.  Treating a generated SID
    as a hit for every item in its collision bucket inflates recommendation
    metrics.  This mapper assigns exactly one catalog item to each SID using a
    deterministic, training-only popularity policy and removes duplicate items
    from a ranked list before item-level evaluation.

    ``item_popularity`` must be computed from training interactions only.  Ties
    are resolved by the smaller item id so all ranks build the same mapping.
    """

    def __init__(
        self,
        semantic_ids: Sequence[Sequence[int]],
        item_popularity: Optional[Union[Mapping[int, int], Sequence[int]]] = None,
        padding_item_id: int = -1,
    ) -> None:
        self.padding_item_id = int(padding_item_id)
        if item_popularity is None:
            item_popularity = {}
        elif not isinstance(item_popularity, Mapping):
            item_popularity = dict(enumerate(item_popularity))

        self._item_sids: Dict[int, Tuple[int, ...]] = {}
        self._popularity: Dict[int, int] = {}
        self._buckets: Dict[Tuple[int, ...], List[int]] = {}
        self.sid_to_item: Dict[Tuple[int, ...], int] = {}
        for item_id, codes in enumerate(semantic_ids):
            sid = tuple(int(code) for code in codes)
            self._item_sids[item_id] = sid
            self._popularity[item_id] = int(item_popularity.get(item_id, 0))
            self._buckets.setdefault(sid, []).append(item_id)
        for sid in self._buckets:
            self._refresh(sid)

    @property
    def num_items(self):
        return len(self._item_sids)

    @property
    def num_unique_sids(self):
        return len(self._buckets)

    @property
    def num_collision_items(self):
        return sum(len(items) for items in self._buckets.values() if len(items) > 1)

    @property
    def max_collision_group(self):
        return max(map(len, self._buckets.values()), default=0)

    def _refresh(self, sid):
        self.sid_to_item[sid] = min(
            self._buckets[sid], key=lambda item_id: (-self._popularity[item_id], item_id)
        )

    def semantic_id(self, item_id: int) -> Optional[Tuple[int, ...]]:
        return self._item_sids.get(int(item_id))

    def bucket_sizes(self):
        """Iterate over all catalog paths with their multiplicities."""
        return ((sid, len(items)) for sid, items in self._buckets.items())

    def register_item(self, item_id: int, semantic_id: Sequence[int], popularity: int = 0) -> None:
        item_id, popularity = int(item_id), int(popularity)
        sid = tuple(int(code) for code in semantic_id)
        if item_id == self.padding_item_id or not sid or popularity < 0:
            raise ValueError("invalid item ID, semantic ID or popularity")
        if self._item_sids.get(item_id) != sid:
            self.remove_item(item_id)
            self._item_sids[item_id] = sid
            self._buckets.setdefault(sid, []).append(item_id)
        self._popularity[item_id] = popularity
        self._refresh(sid)

    def remove_item(self, item_id: int) -> bool:
        item_id = int(item_id)
        sid = self._item_sids.pop(item_id, None)
        if sid is None:
            return False
        del self._popularity[item_id]
        bucket = self._buckets[sid]
        bucket.remove(item_id)
        if bucket:
            self._refresh(sid)
        else:
            del self._buckets[sid]
            del self.sid_to_item[sid]
        return True

    @classmethod
    def from_dataset(cls, dataset) -> "SemanticIdItemMapper":
        """Prefer explicit training prefixes, with a fallback for legacy dataset factories."""
        if hasattr(dataset, "training_sequences"):
            return cls.from_sequences(dataset.sem_ids_list, dataset.training_sequences(), train_holdout=0)
        return cls.from_sequences(dataset.sem_ids_list, dataset.sequences)

    @classmethod
    def from_sequences(
        cls,
        semantic_ids: Sequence[Sequence[int]],
        sequences: Sequence[Sequence[int]],
        train_holdout: int = 2,
        padding_item_id: int = -1,
    ) -> "SemanticIdItemMapper":
        """Build a mapper using only each user's training prefix.

        The repository's leave-one-out protocol reserves the final two items
        for validation and test.  Excluding them here prevents the SID-to-item
        resolver from leaking evaluation targets through popularity counts.
        """
        if train_holdout < 0:
            raise ValueError("train_holdout must be non-negative")
        popularity: Counter[int] = Counter()
        for sequence in sequences:
            end = max(len(sequence) - train_holdout, 0)
            popularity.update(int(item_id) for item_id in sequence[:end])
        return cls(semantic_ids, popularity, padding_item_id=padding_item_id)

    @property
    def collision_rate(self) -> float:
        if self.num_items == 0:
            return 0.0
        return (self.num_items - self.num_unique_sids) / self.num_items

    def resolve_candidates(self, candidates, topk, deduplicate=True):
        """Return padded item IDs and their source beam indices in rank order."""
        if topk < 1:
            raise ValueError("topk must be positive")
        items, indices, seen = [], [], set()
        for index, codes in enumerate(candidates):
            item_id = self.sid_to_item.get(tuple(int(code) for code in codes))
            if item_id is None or (deduplicate and item_id in seen):
                continue
            items.append(item_id)
            indices.append(index)
            seen.add(item_id)
            if len(items) == topk:
                break
        missing = topk - len(items)
        return items + [self.padding_item_id] * missing, indices + [-1] * missing

    def map_predictions(
        self,
        predicted_semantic_ids: torch.Tensor,
        topk: Optional[int] = None,
        deduplicate: bool = True,
        *,
        return_indices: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Map [B,K,C] SIDs to items and, optionally, the retained beam indices."""
        import torch

        if predicted_semantic_ids.ndim != 3:
            raise ValueError("predicted_semantic_ids must have shape [batch, candidates, codes]")
        batch_size, candidates, _ = predicted_semantic_ids.shape
        output_k = candidates if topk is None else topk
        if output_k < 1:
            raise ValueError("topk must be positive")

        items, indices = [], []
        for row in predicted_semantic_ids.detach().cpu().tolist():
            item_row, index_row = self.resolve_candidates(row, output_k, deduplicate)
            items.append(item_row)
            if return_indices:
                indices.append(index_row)

        def tensor(rows):
            return torch.tensor(rows, dtype=torch.long, device=predicted_semantic_ids.device).reshape(
                batch_size, output_k
            )

        if return_indices:
            return tensor(items), tensor(indices)
        return tensor(items)


class TopKAccumulator(TopKEvaluator):
    """Compatibility API for ranking vector-valued semantic IDs or [B, 1] item IDs."""

    def accumulate(self, actual: torch.Tensor, top_k: torch.Tensor) -> None:
        """Match all code positions before computing a rank."""
        if actual.ndim != 2 or top_k.ndim != 3 or actual.shape != (top_k.size(0), top_k.size(2)):
            raise ValueError("expected aligned [batch, codes] and [batch, candidates, codes] tensors")
        self.update_matches((actual.unsqueeze(1) == top_k).all(dim=-1))

    def sync_across_processes(self, accelerator) -> None:
        self.sync(accelerator)

    def reduce(self) -> Dict[str, float]:
        return self.compute()
