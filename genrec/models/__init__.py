"""Model implementations for GenRec (lazy exports to isolate heavy dependencies)."""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    # Sequential baselines & sequence architectures
    "SASRec": "sasrec",
    "HSTU": "hstu",
    "FuXiAlpha": "fuxi_alpha",
    "FuXiBeta": "fuxi_beta",
    "FuXiGamma": "fuxi_gamma",
    # Semantic-ID tokenizers
    "RqVae": "rqvae",
    "QuantizeForwardMode": "rqvae",
    "RqKmeans": "rqkmeans",
    # Generative & LLM recommenders
    "Tiger": "tiger",
    "LCRec": "lcrec",
    "OneRec": "onerec",
    "Cobra": "cobra",
    "RPGModel": "rpg",
    "NoteLLM": "notellm",
    "GRAM": "gram",
    # Feature-mixing CTR ranking models
    "RankMixer": "rankmixer",
    "RankElastor": "rankmixer",
    "Wukong": "wukong",
    "TokenMixerLarge": "tokenmixer_large",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
