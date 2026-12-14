"""GenRec: A Model Zoo and Unified Framework for Generative Recommendation.

Subpackages are loaded lazily so lightweight tooling (CLI, data splitting,
benchmark checks, config inspection) does not require PyTorch or LLM runtimes.
"""
from __future__ import annotations

from importlib import import_module

__version__ = "0.1.0"
__author__ = "Qi Lu"

_SUBPACKAGES = ("core", "models", "modules", "data", "trainers", "utils")
__all__ = [*_SUBPACKAGES, "__version__"]


def __getattr__(name: str):
    if name in _SUBPACKAGES:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
