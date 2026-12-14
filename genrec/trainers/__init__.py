"""Training entrypoints and shared trainer utilities (lazy exports)."""
from __future__ import annotations

from importlib import import_module

_UTIL_EXPORTS = {
    "TrainerConfig": "trainer_utils",
    "setup_accelerator": "trainer_utils",
    "setup_wandb": "trainer_utils",
    "save_checkpoint": "trainer_utils",
    "load_checkpoint": "trainer_utils",
    "get_parameter_count": "trainer_utils",
    "log_training_info": "trainer_utils",
    "set_seed": "trainer_utils",
    "save_run_results": "trainer_utils",
}

_TRAINER_MODULES = {
    "sasrec_trainer",
    "hstu_trainer",
    "fuxi_alpha_trainer",
    "rqvae_trainer",
    "rqkmeans_trainer",
    "tiger_trainer",
    "lcrec_trainer",
    "onerec_sft_trainer",
    "onerec_grpo_trainer",
    "onerec_clm_trainer",
    "cobra_trainer",
    "rpg_trainer",
    "notellm_trainer",
    "gram_trainer",
    "ranking_trainer",
    "rankmixer_trainer",
    "tokenmixer_large_trainer",
}

__all__ = sorted(_TRAINER_MODULES) + list(_UTIL_EXPORTS)


def __getattr__(name: str):
    if name in _UTIL_EXPORTS:
        value = getattr(import_module(f"{__name__}.{_UTIL_EXPORTS[name]}"), name)
        globals()[name] = value
        return value
    if name in _TRAINER_MODULES:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
