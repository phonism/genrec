"""Metrics for prepared evaluation loaders. Importable without torch."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def local_eval_rows(accelerator, batch_size: int) -> int:
    """Exclude the repeated rows in an Accelerate even-batch tail before reducing.

    Accelerate partitions the final global batch in rank order. Apply this to
    the original local batch *before* task-specific filtering. Already gathered
    tensors from gather_for_metrics must not be trimmed or reduced again.
    """
    if getattr(accelerator, "num_processes", 1) <= 1:
        return batch_size
    state = getattr(accelerator, "gradient_state", None)
    if not getattr(state, "end_of_dataloader", False):
        return batch_size
    remaining = getattr(state, "remainder", -1)
    if remaining <= 0:
        return batch_size
    offset = accelerator.process_index * batch_size
    return max(0, min(batch_size, remaining - offset))


class TopKEvaluator:
    """Vectorized Recall@K, NDCG@K, and optional MRR evaluator with distributed sync.

    Works on GPU or CPU without Python per-sample loops. Accepts scalar item IDs
    ``targets: [B]`` and ranked item IDs ``predictions: [B, K]``.
    """

    def __init__(
        self,
        ks: Sequence[int] = (1, 5, 10),
        compute_mrr: bool = False,
        mrr_cutoff: int = 2500,
    ) -> None:
        self.ks = tuple(sorted(set(int(k) for k in ks)))
        if not self.ks or self.ks[0] < 1:
            raise ValueError("ks must contain positive integers")
        self.compute_mrr = compute_mrr
        self.mrr_cutoff = int(mrr_cutoff)
        self.reset()

    def reset(self) -> None:
        self.total = 0
        self.recalls: dict[int, float] = {k: 0.0 for k in self.ks}
        self.ndcgs: dict[int, float] = {k: 0.0 for k in self.ks}
        self.mrr_sum: float = 0.0

    def update(self, targets: Any, top_k_ids: Any, *, accelerator: Any = None) -> None:
        """Accumulate a batch of ``targets [B]`` and ``top_k_ids [B, K]``."""
        if targets.ndim == 2 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        if targets.ndim != 1 or top_k_ids.ndim != 2:
            raise ValueError("TopKEvaluator expects targets [B] and top_k_ids [B, K]")

        if len(targets) != len(top_k_ids) or top_k_ids.shape[1] == 0:
            raise ValueError("expected aligned batches and at least one ranked candidate")
        count = local_eval_rows(accelerator, len(targets))
        targets, top_k_ids = targets[:count], top_k_ids[:count]
        self.update_matches(top_k_ids.eq(targets.unsqueeze(1)))

    def update_matches(self, matches):
        """Accumulate a boolean [B, K] hit matrix, counting only the first match."""
        import torch

        if matches.ndim != 2 or not matches.shape[1]:
            raise ValueError(
                "expected a [batch, candidates] match matrix with at least one candidate"
            )
        if not len(matches):
            return
        found = matches.any(dim=1)
        rank = matches.int().argmax(dim=1)
        discount = (rank.float() + 2).log2().reciprocal()
        # One transfer per batch for all cutoffs. A miss stays a miss even when
        # the requested K exceeds the number of generated candidates.
        totals = []
        for k in self.ks:
            hit = found & (rank < k)
            totals.extend((hit.float().sum(), (hit * discount).sum()))
        if self.compute_mrr:
            # Preserve the historical FuXi convention for items outside the shortlist.
            rank_1based = torch.where(found, rank + 1, self.mrr_cutoff + 1)
            totals.append(rank_1based.float().reciprocal().sum())
        values = torch.stack(totals).tolist()
        for index, k in enumerate(self.ks):
            self.recalls[k] += values[2 * index]
            self.ndcgs[k] += values[2 * index + 1]
        if self.compute_mrr:
            self.mrr_sum += values[-1]
        self.total += len(matches)

    def sync(self, accelerator: Any) -> None:
        """All-reduce raw counts across distributed ranks so every rank sees identical metrics."""
        import torch

        if accelerator is None or getattr(accelerator, "num_processes", 1) <= 1:
            return
        values = [float(self.total)]
        for k in self.ks:
            values.extend([self.recalls[k], self.ndcgs[k]])
        if self.compute_mrr:
            values.append(self.mrr_sum)
        tensor = torch.tensor(values, device=accelerator.device, dtype=torch.float64)
        reduced = accelerator.reduce(tensor, reduction="sum").tolist()
        self.total = int(round(reduced[0]))
        idx = 1
        for k in self.ks:
            self.recalls[k] = float(reduced[idx])
            self.ndcgs[k] = float(reduced[idx + 1])
            idx += 2
        if self.compute_mrr:
            self.mrr_sum = float(reduced[idx])

    def compute(self) -> dict[str, float]:
        denom = float(self.total) if self.total > 0 else 1.0
        result: dict[str, float] = {}
        for k in self.ks:
            result[f"Recall@{k}"] = self.recalls[k] / denom if self.total > 0 else 0.0
            result[f"NDCG@{k}"] = self.ndcgs[k] / denom if self.total > 0 else 0.0
        if self.compute_mrr:
            result["MRR"] = self.mrr_sum / denom if self.total > 0 else 0.0
        return result


def evaluate_next_item(model, dataloader, accelerator, top_ks, *, use_timestamps=False):
    """Shared full-catalog evaluation for next-item models that reserve item zero."""
    from tqdm import tqdm

    model.eval()
    raw_model = accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
    evaluator = TopKEvaluator(ks=top_ks)
    for batch in tqdm(
        dataloader, desc="Evaluating", disable=not getattr(accelerator, "is_main_process", True)
    ):
        inputs = batch["input_ids"].to(accelerator.device)
        targets = batch["targets"].to(accelerator.device)
        kwargs = (
            {"timestamps": batch["timestamps"].to(accelerator.device)} if use_timestamps else {}
        )
        predictions = raw_model.predict(inputs, top_k=max(evaluator.ks), **kwargs)
        evaluator.update(targets, predictions, accelerator=accelerator)
    evaluator.sync(accelerator)
    return evaluator.compute()


class BinaryCTREvaluator:
    """Distributed-safe binary CTR evaluator (AUC and LogLoss)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._labels: list[Any] = []
        self._probs: list[Any] = []

    def update(
        self, labels: Any, logits: Any, accelerator: Any = None, *, valid_rows: Any = None
    ) -> None:
        y = labels.reshape(-1)
        p = logits.sigmoid().reshape(-1)
        distributed = getattr(accelerator, "num_processes", 1) > 1
        if valid_rows is not None:
            # Pre-sharded streams carry an explicit mask instead of an Accelerate remainder.
            valid_rows = valid_rows.reshape(-1)
            if distributed:
                y, p, valid_rows = accelerator.gather((y, p, valid_rows))
            y, p = y[valid_rows], p[valid_rows]
        elif distributed:
            y, p = accelerator.gather_for_metrics((y, p))
        self._labels.append(y.detach().float().cpu().numpy())
        self._probs.append(p.detach().float().cpu().numpy())

    def compute(self) -> dict[str, float]:
        import numpy as np
        from sklearn.metrics import log_loss, roc_auc_score

        if not self._labels:
            raise ValueError("empty CTR evaluation loader")
        y = np.concatenate(self._labels)
        p = np.concatenate(self._probs).astype(np.float64)
        return {
            "AUC": float(roc_auc_score(y, p)),
            "logloss": float(log_loss(y, np.clip(p, 1e-7, 1.0 - 1e-7), labels=[0, 1])),
        }
