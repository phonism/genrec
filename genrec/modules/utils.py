"""
utils
"""
import argparse
import gin
import logging
import os
import re
import torch
from datetime import datetime
from genrec.data.schemas import TokenizedSeqBatch
from einops import rearrange
from torch import Tensor


def setup_logger(save_dir: str, name: str = "train") -> logging.Logger:
    """
    Setup logger to write to both file and console.

    Args:
        save_dir: Directory to save log file
        name: Logger name (also used in log filename)

    Returns:
        Configured logger instance
    """
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # File handler - debug level
    log_file = os.path.join(save_dir, f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    # Console handler - info level
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def reset_kv_cache(fn):
    """
    Reset the kv cache before and after the function call.
    """
    def inner(self, *args, **kwargs):
        """
        Set the model to evaluation mode and restore the original mode after the function call.
        """
        self.decoder.reset_kv_cache()
        out = fn(self, *args, **kwargs)
        self.decoder.reset_kv_cache()
        return out
    
    return inner


def reset_encoder_cache(fn):
    """
    Reset the encoder cache before and after the function call.
    """
    def inner(self, *args, **kwargs):
        """
        Set the model to evaluation mode and restore the original mode after the function call.
        """
        if self.jagged_mode:
            self.transformer.cached_enc_output = None
        out = fn(self, *args, **kwargs)
        if self.jagged_mode:
            self.transformer.cached_enc_output = None
        return out
    
    return inner


def eval_mode(fn):
    """
    Set the model to evaluation mode and restore the original mode after the function call.
    """
    def inner(self, *args, **kwargs):
        """
        Set the model to evaluation mode and restore the original mode after the function call.
        """
        was_training = self.training
        self.eval()
        out = fn(self, *args, **kwargs)
        self.train(was_training)
        return out

    return inner


def select_columns_per_row(x: Tensor, indices: Tensor) -> torch.Tensor:
    """
    Select columns from a tensor for each row.
    """
    assert x.shape[0] == indices.shape[0]
    assert indices.shape[1] <= x.shape[1]

    B = x.shape[0]
    return x[
        rearrange(torch.arange(B, device=x.device), "B -> B 1"), indices
    ]


def maybe_repeat_interleave(x, repeats, dim):
    """
    Repeat the tensor along the given dimension, but only for the first row.
    """
    if not isinstance(x, Tensor):
        return x
    return x.repeat_interleave(repeats, dim=dim)


# Process-global context populated by parse_config(). Lets trainers read the
# resolved --split without threading it through every gin signature.
_RUN_CONTEXT: dict = {}


def get_run_split(default: str = "unknown") -> str:
    """Return --split as resolved by the most recent parse_config() call."""
    return _RUN_CONTEXT.get("split", default)


_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_config_env(text: str) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` placeholders using ``os.environ``."""
    def _replace(match: re.Match) -> str:
        name, default = match.group(1), match.group(2)
        value = os.environ.get(name)
        if value is not None:
            return value
        if default is not None:
            return default
        return match.group(0)

    return _ENV_VAR_RE.sub(_replace, text)


def parse_config():
    """
    Parse the gin config file with ``{split}`` and ``${ENV_VAR:-default}`` support.

    Examples:
        python trainer.py config.gin --split beauty
        python trainer.py config.gin --split sports --gin "train.epochs=500"
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", type=str, help="Path to gin config file.")
    parser.add_argument("--split", type=str, default="beauty",
                        help="Dataset split (beauty, sports, toys, clothing). Replaces {split} in config.")
    parser.add_argument("--gin", action="append", default=[],
                        help="Gin parameter overrides (can be specified multiple times).")
    args = parser.parse_args()

    # Read config file
    with open(args.config_path, 'r', encoding='utf-8') as f:
        config_content = f.read()

    # Expand environment variables and {split} placeholder
    config_content = expand_config_env(config_content)
    if args.split:
        config_content = config_content.replace('{split}', args.split)

    # Parse config
    gin.parse_config(config_content)

    # Apply additional gin bindings (also expand env vars and {split})
    if args.gin:
        bindings = [expand_config_env(g) for g in args.gin]
        if args.split:
            bindings = [g.replace('{split}', args.split) for g in bindings]
        gin.parse_config(bindings)

    _RUN_CONTEXT["split"] = args.split
    _RUN_CONTEXT["config_path"] = args.config_path
    return args


@torch.no_grad
def compute_debug_metrics(batch: TokenizedSeqBatch, model_output=None, prefix: str="") -> dict:
    """
    Compute debug metrics for a batch of sequences.
    """
    seq_lengths = batch.seq_mask.sum(axis=1).to(torch.float32)
    prefix = prefix + "_"
    debug_metrics = {
        prefix + f"seq_length_p{q}": torch.quantile(seq_lengths, q=q).detach().cpu().item() 
        for q in [0.25, 0.5, 0.75, 0.9, 1]
    }
    if model_output is not None:
        loss_debug_metrics = {
            prefix + f"loss_{d}": model_output.loss_d[d].detach().cpu().item() \
            for d in range(batch.sem_ids_fut.shape[1])
        }
        debug_metrics.update(loss_debug_metrics)
    return debug_metrics
