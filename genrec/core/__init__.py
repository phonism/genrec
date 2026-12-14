"""GenRec Core: orthogonal abstractions for data, tokenizers, decoding, models, and training."""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    # Data layer
    "SequenceSample": "data",
    "SequenceSplitResult": "data",
    "CanonicalSequenceDataset": "data",
    "StreamingParquetRankingDataset": "data",
    "split_interactions": "data",
    "ranking_feature_specs": "data",
    # Tokenizer layer
    "CodebookHealth": "tokenizer",
    "ItemTokenizer": "tokenizer",
    "RqKmeansTokenizer": "tokenizer",
    "RqVaeTokenizer": "tokenizer",
    "compute_codebook_health": "tokenizer",
    "append_disambiguation_code": "tokenizer",
    "register_tokenizer": "tokenizer",
    "get_tokenizer": "tokenizer",
    "list_tokenizers": "tokenizer",
    # Decoding layer
    "CatalogTrie": "decoding",
    "LLMCodebookMixin": "decoding",
    # Model registry
    "TaskType": "model",
    "ModelSpec": "model",
    "register_model": "model",
    "get_model_spec": "model",
    "list_models": "model",
    "build_model": "model",
    "parameter_summary": "model",
    # Engine & evaluation
    "TrainConfig": "engine",
    "TrainState": "checkpoint",
    "EngineResult": "engine",
    "TrainerEngine": "engine",
    "TopKEvaluator": "evaluation",
    "BinaryCTREvaluator": "evaluation",
    "atomic_torch_save": "checkpoint",
    # Serving pipeline
    "RecommendationResult": "pipeline",
    "GenerativeRecPipeline": "pipeline",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
