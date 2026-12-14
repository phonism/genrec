"""Data loading and preprocessing utilities for GenRec (lazy exports)."""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "SeqData": "schemas",
    "SeqBatch": "schemas",
    "TokenizedSeqBatch": "schemas",
    "cycle": "utils",
    "select_protocol_sequences": "evaluation_protocol",
    "ProtocolInfo": "evaluation_protocol",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
