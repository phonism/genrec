"""Amazon sequence adapter for HSTU."""
import gin

from genrec.data.amazon_sequences import AmazonNextItemDataset, collate_next_items


@gin.configurable
class AmazonHSTUDataset(AmazonNextItemDataset):
    """One sequence per user, including timestamps aligned with the input items."""

    with_timestamps = True


def hstu_collate_fn(batch, max_seq_len: int = 50, *, legacy_padding=False):
    return collate_next_items(
        batch, max_seq_len, training=True, timestamps=True, legacy_padding=legacy_padding
    )


def hstu_eval_collate_fn(batch, max_seq_len: int = 50):
    return collate_next_items(batch, max_seq_len, training=False, timestamps=True)
