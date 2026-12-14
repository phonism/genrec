"""Reusable building blocks for GenRec models (lazy exports)."""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "ReconstructionLoss": "loss",
    "CategoricalReconstructionLoss": "loss",
    "QuantizeLoss": "loss",
    "TopKAccumulator": "metrics",
    "SemanticIdItemMapper": "metrics",
    "PrefixTrie": "prefix_trie",
    "L2Norm": "normalize",
    "RMSNorm": "normalize",
    "SemIdEmbedding": "embedding",
    "UserIdEmbedding": "embedding",
    "parse_config": "utils",
    "setup_logger": "utils",
    "get_run_split": "utils",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
