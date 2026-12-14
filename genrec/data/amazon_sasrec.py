"""Amazon sequence adapter for SASRec."""
import random

import gin
import torch

from genrec.data.amazon_sequences import AmazonNextItemDataset, collate_next_items


@gin.configurable
class AmazonSASRecDataset(AmazonNextItemDataset):
    """One sequence per user, with multi-position supervision during training."""


def sasrec_collate_fn(batch, max_seq_len: int = 50, num_items: int = 0, *, legacy_padding=False):
    """Create next-item pairs, optionally with one BCE negative per valid position."""
    result = collate_next_items(batch, max_seq_len, training=True, legacy_padding=legacy_padding)
    if num_items <= 0:
        return result
    if num_items == 1:
        raise ValueError("negative sampling requires at least two items")

    targets = result["targets"]
    if legacy_padding:
        # Preserve the historical Python RNG stream, including rejected draws.
        def draw(positive):
            if not positive:
                return 0
            negative = random.randint(1, num_items)
            while negative == positive:
                negative = random.randint(1, num_items)
            return negative

        negatives = torch.tensor([[draw(t) for t in row] for row in targets.tolist()])
    else:
        # Map N-1 uniform outcomes onto [1, N] with the positive ID removed.
        negatives = torch.randint(1, num_items, targets.shape)
        negatives.add_(negatives >= targets).masked_fill_(targets == 0, 0)
    result["negatives"] = negatives
    return result


def sasrec_eval_collate_fn(batch, max_seq_len: int = 50):
    return collate_next_items(batch, max_seq_len, training=False)
