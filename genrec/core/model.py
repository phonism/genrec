"""Task taxonomy, lightweight model registry, and parameter diagnostics.

The registry stays completely lazy: listing or inspecting models never imports
PyTorch, Transformers, or FAISS until ``build_model()`` resolves a model class.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from typing import Any, Dict, List, Optional


class TaskType(str, Enum):
    SEQUENTIAL = "sequential"
    GENERATIVE = "generative"
    RANKING = "ranking"
    TOKENIZER = "tokenizer"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata connecting a model's class, task domain, trainer, and default config."""

    name: str
    task: TaskType
    model_cls: str  # "module.path:ClassName"
    trainer_module: str
    default_config: str
    description: str

    def load_class(self) -> Any:
        module_name, cls_name = self.model_cls.split(":", 1)
        return getattr(import_module(module_name), cls_name)


_MODEL_REGISTRY: Dict[str, ModelSpec] = {}


def register_model(spec: ModelSpec) -> ModelSpec:
    _MODEL_REGISTRY[spec.name.lower()] = spec
    return spec


def get_model_spec(name: str) -> ModelSpec:
    key = name.lower()
    if key not in _MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}; registered: {sorted(_MODEL_REGISTRY)}")
    return _MODEL_REGISTRY[key]


def list_models(task: Optional[TaskType] = None) -> List[ModelSpec]:
    specs = list(_MODEL_REGISTRY.values())
    if task is not None:
        specs = [s for s in specs if s.task == task]
    return sorted(specs, key=lambda s: (s.task.value, s.name))


def build_model(name: str, **kwargs: Any) -> Any:
    """Instantiate a registered model lazily by name."""
    cls = get_model_spec(name).load_class()
    return cls(**kwargs)


def parameter_summary(model: Any) -> Dict[str, int]:
    """Uniform parameter count breakdown across sequential, generative, and CTR models."""
    import torch.nn as nn

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    embedding = sum(
        m.weight.numel() for m in model.modules() if isinstance(m, nn.Embedding)
    )
    return {
        "parameters_total": total,
        "parameters_trainable": trainable,
        "parameters_embedding": embedding,
        "parameters_non_embedding": total - embedding,
    }


def _register_builtins() -> None:
    builtins = [
        # Sequential retrieval baselines & architectures
        ModelSpec("sasrec", TaskType.SEQUENTIAL, "genrec.models.sasrec:SASRec",
                  "genrec.trainers.sasrec_trainer", "config/sasrec/amazon.gin",
                  "Self-Attentive Sequential Recommendation"),
        ModelSpec("hstu", TaskType.SEQUENTIAL, "genrec.models.hstu:HSTU",
                  "genrec.trainers.hstu_trainer", "config/hstu/amazon.gin",
                  "Hierarchical Sequential Transduction Unit (SiLU + temporal RAB)"),
        ModelSpec("fuxi_alpha", TaskType.SEQUENTIAL, "genrec.models.fuxi_alpha:FuXiAlpha",
                  "genrec.trainers.fuxi_alpha_trainer", "config/fuxi_alpha/ml1m.gin",
                  "FuXi-alpha multi-channel position/time/content sequence model"),
        ModelSpec("fuxi_beta", TaskType.SEQUENTIAL, "genrec.models.fuxi_beta:FuXiBeta",
                  "genrec.trainers.fuxi_alpha_trainer", "config/fuxi_beta/ml1m.gin",
                  "FuXi-beta QK-free power-law temporal sequence model"),
        ModelSpec("fuxi_gamma", TaskType.SEQUENTIAL, "genrec.models.fuxi_gamma:FuXiGamma",
                  "genrec.trainers.fuxi_alpha_trainer", "config/fuxi_gamma/ml1m.gin",
                  "FuXi-gamma dense causal base with exponential-power time decay"),
        # Semantic-ID tokenizers
        ModelSpec("rqvae", TaskType.TOKENIZER, "genrec.models.rqvae:RqVae",
                  "genrec.trainers.rqvae_trainer", "config/tiger/amazon/rqvae.gin",
                  "Residual Quantized VAE semantic-ID tokenizer"),
        ModelSpec("rqkmeans", TaskType.TOKENIZER, "genrec.models.rqkmeans:RqKmeans",
                  "genrec.trainers.rqkmeans_trainer", "config/onerec/amazon/rqkmeans.gin",
                  "Residual Quantized K-Means semantic-ID tokenizer"),
        # Generative recommenders
        ModelSpec("tiger", TaskType.GENERATIVE, "genrec.models.tiger:Tiger",
                  "genrec.trainers.tiger_trainer", "config/tiger/amazon/tiger.gin",
                  "T5 generative retrieval over RQ-VAE semantic IDs"),
        ModelSpec("lcrec", TaskType.GENERATIVE, "genrec.models.lcrec:LCRec",
                  "genrec.trainers.lcrec_trainer", "config/lcrec/amazon/lcrec.gin",
                  "LLM with collaborative semantic-ID tokens"),
        ModelSpec("onerec", TaskType.GENERATIVE, "genrec.models.onerec:OneRec",
                  "genrec.trainers.onerec_sft_trainer", "config/onerec/amazon/sft.gin",
                  "Qwen + RQ-KMeans SFT / GRPO / CLM generative recommender"),
        ModelSpec("cobra", TaskType.GENERATIVE, "genrec.models.cobra:Cobra",
                  "genrec.trainers.cobra_trainer", "config/cobra/amazon/cobra.gin",
                  "Cascaded sparse-dense generative recommendation"),
        ModelSpec("rpg", TaskType.GENERATIVE, "genrec.models.rpg:RPGModel",
                  "genrec.trainers.rpg_trainer", "config/rpg/amazon.gin",
                  "Parallel semantic-ID generation with OPQ and optional graph decoding"),
        ModelSpec("notellm", TaskType.GENERATIVE, "genrec.models.notellm:Query2Embedding",
                  "genrec.trainers.notellm_trainer", "config/notellm/amazon.gin",
                  "Retrievable LLM (GCL + CSFT) item-to-item recommender"),
        ModelSpec("gram", TaskType.GENERATIVE, "genrec.models.gram:GRAM",
                  "genrec.trainers.gram_trainer", "config/gram/amazon/gram.gin",
                  "Multi-granularity lexical-ID generative retrieval (experimental)"),
        # CTR / feature-mixing ranking models
        ModelSpec("rankmixer", TaskType.RANKING, "genrec.models.rankmixer:RankMixer",
                  "genrec.trainers.rankmixer_trainer", "config/rankmixer/criteo_x1.gin",
                  "Token-mixing CTR ranking architecture"),
        ModelSpec("rankelastor", TaskType.RANKING, "genrec.models.rankmixer:RankElastor",
                  "genrec.trainers.rankmixer_trainer", "config/rankelastor/criteo_x1.gin",
                  "Full-mixing + gated-FFN CTR ranking architecture"),
        ModelSpec("wukong", TaskType.RANKING, "genrec.models.wukong:Wukong",
                  "genrec.trainers.ranking_trainer", "config/wukong/criteo_x1.gin",
                  "Low-rank FMB + LCB feature-interaction CTR architecture"),
        ModelSpec("tokenmixer_large", TaskType.RANKING, "genrec.models.tokenmixer_large:TokenMixerLarge",
                  "genrec.trainers.tokenmixer_large_trainer", "config/tokenmixer_large/criteo_dense_adam_fp32.gin",
                  "Dense / sparse per-token MoE CTR architecture"),
    ]
    for spec in builtins:
        register_model(spec)


_register_builtins()
