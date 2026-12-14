"""Validate original Parquet dtypes before stacking or joining CTR batches."""

from __future__ import annotations

import numpy as np


def ranking_column(column, name, spec=None, *, validate_vocab=True):
    """Return numeric features and binary labels as float32, categorical IDs as int64."""
    if column.null_count:
        raise ValueError(f"null values in {name}")
    values = column.to_numpy(zero_copy_only=False)
    if spec is None:
        if not np.isin(values, [0, 1]).all():
            raise ValueError("CTR labels must be binary")
        return values.astype(np.float32, copy=False)
    if spec["type"] == "numeric":
        arr = values.astype(np.float32, copy=False)
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite numeric values in {name}")
        return arr

    # Check each original dtype. Concatenating int64 and uint64 first would
    # silently promote both to floating point and round IDs above 2**53.
    vocab = spec["vocab_size"]
    kind = values.dtype.kind
    if kind == "f":
        if (
            vocab > 2 ** (np.finfo(values.dtype).nmant + 1)
            or not np.isfinite(values).all()
            or (values != np.floor(values)).any()
        ):
            raise ValueError(f"categorical IDs must be exact integers for {name}")
        in_range = (values >= -(2**63)) & (values < 2**63)
        if not in_range.all():
            raise ValueError(f"categorical IDs must be representable as int64 for {name}")
    elif kind not in "iu" or (kind == "u" and (values > np.iinfo(np.int64).max).any()):
        raise ValueError(f"categorical IDs must be representable as int64 for {name}")
    if validate_vocab and ((values < 0).any() or (values >= vocab).any()):
        raise ValueError(f"categorical IDs outside training vocabulary [0, {vocab}) for {name}")
    return values.astype(np.int64, copy=False)
