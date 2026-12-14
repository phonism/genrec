"""Training progress and checkpoint I/O. Importing this module does not require torch."""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4


def atomic_torch_save(payload: Any, path: str | Path) -> Path:
    """Replace a checkpoint only after the complete payload has been written."""
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, str(tmp))
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def _generators(loader):
    """Explicit DataLoader and RandomSampler generators are independent of torch's global RNG."""
    batch_sampler = getattr(loader, "batch_sampler", None)
    generators = {
        "loader": getattr(loader, "generator", None),
        "sampler": getattr(getattr(loader, "sampler", None), "generator", None),
        "batch_sampler": getattr(getattr(batch_sampler, "sampler", None), "generator", None),
        "synchronized": getattr(loader, "synchronized_generator", None),
    }
    seen = set()
    for name, generator in generators.items():
        if generator is not None and id(generator) not in seen:
            seen.add(id(generator))
            yield name, generator


def capture_rng(loader, accelerator):
    import torch

    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    for name, generator in _generators(loader):
        state[name] = generator.get_state()
    if getattr(accelerator.device, "type", None) == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(accelerator.device)
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        # Keep the payload loadable with weights_only=True.
        name, keys, *rest = np.random.get_state()
        state["numpy"] = (name, keys.tolist(), *rest)
    return state


def restore_rng(state, loader, accelerator):
    if not state:
        return
    import torch

    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    for name, generator in _generators(loader):
        if name in state:
            generator.set_state(state[name].cpu())
    if "cuda" in state and getattr(accelerator.device, "type", None) == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), accelerator.device)
    if "numpy" in state:
        import numpy as np

        np.random.set_state(state["numpy"])


@dataclass
class TrainState:
    """The next unread batch, optimizer updates, and the validation selection so far."""

    best_metric: float
    next_epoch: int = 0
    batch_in_epoch: int = 0
    epoch_loss: float = 0.0
    global_step: int = 0
    wait: int = 0
    best_epoch: int = -1
    best_step: int = -1
    valid_metrics: dict | None = None
    best_checkpoint: Path | None = None
    best_id: str | None = None
    epoch_rng: dict | None = None
    rng_state: dict | None = None

    @classmethod
    def from_checkpoint(cls, data, config, source=None, *, steps_per_epoch=None):
        next_epoch = int(data.get("next_epoch", data.get("start_epoch", data.get("epoch", -1) + 1)))
        step = int(data.get("global_step", next_epoch * (steps_per_epoch or 0)))
        state = cls(
            next_epoch=next_epoch,
            batch_in_epoch=int(data.get("batch_in_epoch", 0)),
            epoch_loss=float(data.get("epoch_loss", 0.0)),
            global_step=step,
            wait=int(data.get("wait", 0)),
            best_metric=float(data.get("best_metric", config.initial_best())),
            best_epoch=int(data.get("best_epoch", -1)),
            best_step=int(data.get("best_step", -1)),
            valid_metrics=data.get("valid_metrics"),
            best_id=data.get("best_id"),
            epoch_rng=data.get("epoch_rng"),
            rng_state=data.get("rng_state"),
        )
        if min(next_epoch, step, state.wait, state.batch_in_epoch) < 0:
            raise ValueError("negative progress in training checkpoint")
        if source is not None and (
            data.get("checkpoint_tag") == "best"
            or (
                "checkpoint_tag" not in data
                and source.name == "checkpoint_best.pt"
                and "epoch" in data
            )
        ):
            # A selected file remains its own reference even if moved or renamed.
            state.best_checkpoint = source
            state.best_epoch = int(data["epoch"])
            state.best_step = step
        elif data.get("best_checkpoint"):
            path = Path(data["best_checkpoint"])
            state.best_checkpoint = source.parent / path if source is not None else path
        return state

    def select(self, epoch, metrics=None, score=None):
        self.best_epoch = epoch
        self.best_step = self.global_step
        self.wait = 0
        self.valid_metrics = dict(metrics) if metrics is not None else None
        if score is not None:
            self.best_metric = score

    def metadata(self, epoch, directory):
        path = self.best_checkpoint
        if path is not None:
            path = (
                path.name if path.parent.resolve() == directory.resolve() else str(path.resolve())
            )
        return {
            "epoch": epoch,
            "next_epoch": self.next_epoch,
            "global_step": self.global_step,
            "batch_in_epoch": self.batch_in_epoch,
            "epoch_loss": self.epoch_loss,
            "epoch_rng": self.epoch_rng,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "best_step": self.best_step,
            "valid_metrics": self.valid_metrics,
            "wait": self.wait,
            "best_checkpoint": path,
            "best_id": self.best_id,
        }


class CheckpointStore:
    """Default full-state checkpoints, with optional model-specific serialization hooks."""

    def __init__(
        self,
        config,
        accelerator,
        model,
        optimizer,
        scheduler,
        loader,
        *,
        best_path,
        save_fn=None,
        load_fn=None,
        extra=None,
    ):
        self.config = config
        self.accelerator = accelerator
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loader = loader
        self.best_path = best_path
        self.save_fn = save_fn
        self.load_fn = load_fn
        self.extra = extra or {}
        self.selection_context = {
            name: getattr(config, name)
            for name in (
                "model_name",
                "split",
                "evaluation_protocol",
                "monitor_metric",
                "monitor_mode",
                "training_variant",
                "loss_type",
            )
        }

    def _check_context(self, data):
        context = data.get("selection_context")
        if context is None:
            if "epoch" in data and self.config.training_variant is not None:
                raise ValueError(
                    "legacy checkpoint uses the original training variant. "
                    "Use train.legacy_padding=True for original SASRec/HSTU checkpoints "
                    "or train.streaming=False for original CTR checkpoints."
                )
            return
        changed = [
            key for key, value in self.selection_context.items() if context.get(key) != value
        ]
        if changed:
            raise ValueError(
                f"resume checkpoint has incompatible selection settings: {', '.join(changed)}"
            )
        if data.get("batch_in_epoch"):
            for key in ("batch_size", "gradient_accumulation_steps", "max_train_batches"):
                if key in data and data[key] != getattr(self.config, key):
                    raise ValueError(f"{key} must match when resuming a partial epoch")
            if data.get("world_size", 1) != getattr(self.accelerator, "num_processes", 1):
                raise ValueError("world size must match when resuming a partial epoch")

    def resume(self, initial_state=None, *, steps_per_epoch=None):
        import torch

        source = Path(self.config.resume_from) if self.config.resume_from else None
        data = {}
        if source is not None:
            if not source.is_file():
                raise FileNotFoundError(f"resume checkpoint not found: {source}")
            data = torch.load(str(source), map_location="cpu", weights_only=False)
            self._check_context(data)
            self.accelerator.unwrap_model(self.model).load_state_dict(data.get("model", data))
            if "optimizer" in data:
                self.optimizer.load_state_dict(data["optimizer"])
            if self.scheduler is not None and data.get("scheduler") is not None:
                self.scheduler.load_state_dict(data["scheduler"])
        if initial_state:
            self._check_context(initial_state)
            data.update(initial_state)
        scaler = getattr(self.accelerator, "scaler", None)
        if scaler is not None and data.get("scaler") is not None:
            scaler.load_state_dict(data["scaler"])
        state = TrainState.from_checkpoint(
            data, self.config, source, steps_per_epoch=steps_per_epoch
        )
        if data.get("rank_rng"):
            rank = self.accelerator.process_index
            if len(data["rank_rng"]) != self.accelerator.num_processes:
                raise ValueError("resuming distributed RNG state requires the original world size")
            state.epoch_rng, state.rng_state = data["rank_rng"][rank]
        # Legacy periodic checkpoints stored the score but no selection reference.
        if (
            source
            and state.best_checkpoint is None
            and state.best_epoch < 0
            and math.isfinite(state.best_metric)
            and "checkpoint_tag" not in data
        ):
            sibling = source.with_name(self.best_path.name)
            if not sibling.is_file():
                raise FileNotFoundError(f"missing legacy best checkpoint: {sibling}")
            best = torch.load(str(sibling), map_location="cpu", weights_only=False)
            if (
                best.get("best_metric") != state.best_metric
                or "valid_metrics" not in best
                or not 0 <= best.get("epoch", -1) < state.next_epoch
            ):
                raise RuntimeError(f"legacy best checkpoint does not match selection: {sibling}")
            state.best_epoch = int(best["epoch"])
            state.best_step = int(
                best.get("global_step", (state.best_epoch + 1) * (steps_per_epoch or 0))
            )
            state.valid_metrics = best["valid_metrics"]
            state.best_checkpoint = sibling
        return state

    def save(self, tag, epoch, state):
        acc = self.accelerator
        if tag == "best":
            state.best_checkpoint = self.best_path if self.save_fn is None else None
            # A later run may reuse the same path, step and even validation score.
            state.best_id = uuid4().hex if acc.is_main_process else None
        meta = state.metadata(epoch, self.best_path.parent)
        meta["selection_context"] = self.selection_context
        meta["batch_size"] = self.config.batch_size
        meta["gradient_accumulation_steps"] = self.config.gradient_accumulation_steps
        meta["max_train_batches"] = self.config.max_train_batches
        meta["world_size"] = getattr(acc, "num_processes", 1)
        meta["checkpoint_tag"] = tag
        meta["rng_state"] = capture_rng(self.loader, acc)
        scaler = getattr(acc, "scaler", None)
        if scaler is not None:
            meta["scaler"] = scaler.state_dict()
        if self.save_fn is not None:
            # FSDP and in-memory adapters can require participation by every rank.
            path = self.save_fn(
                tag,
                epoch,
                self.model,
                {
                    **meta,
                    "optimizer": self.optimizer,
                    "scheduler": self.scheduler,
                },
            )
            if tag == "best" and path is not None:
                state.best_checkpoint = Path(path)
            return

        if getattr(acc, "num_processes", 1) > 1:
            import torch.distributed as dist

            if dist.is_initialized():
                # Workers intentionally have different RNG streams. Never replay rank 0
                # on every worker after resuming a distributed run.
                states = [None] * acc.num_processes
                dist.all_gather_object(states, (state.epoch_rng, meta["rng_state"]))
                meta["rank_rng"] = states
        if not acc.is_main_process:
            return

        target = (
            self.best_path if tag == "best" else self.best_path.with_name(f"checkpoint_{tag}.pt")
        )
        payload = {
            **self.extra,
            **meta,
            "model": acc.unwrap_model(self.model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        if self.scheduler is not None:
            payload["scheduler"] = self.scheduler.state_dict()
        atomic_torch_save(payload, target)

    def load_selected(self, state):
        """Reload only the selection made by this run or explicitly inherited on resume."""
        import torch

        if self.load_fn is not None:
            self.load_fn(self.model)
            return
        path = state.best_checkpoint
        if path is None or not path.is_file():
            raise FileNotFoundError(f"selected best checkpoint not found: {path}")
        data = torch.load(str(path), map_location="cpu", weights_only=False)
        if self.save_fn is None:
            if (
                data.get("epoch") != state.best_epoch
                or data.get("global_step", state.best_step) != state.best_step
                or data.get("best_metric") != state.best_metric
                or (state.best_id is not None and data.get("best_id") != state.best_id)
            ):
                raise RuntimeError(f"best checkpoint does not match the selected model: {path}")
        self.accelerator.unwrap_model(self.model).load_state_dict(data.get("model", data))
