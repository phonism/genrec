"""Shared training loop, selection policy and result logging.

Evaluators passed to fit must return globally synchronized validation metrics.
Model-specific checkpoint hooks are invoked on all ranks.
"""
from __future__ import annotations

import json
import math
import os
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from genrec.core.checkpoint import (
    CheckpointStore,
    TrainState,
    atomic_torch_save,
    capture_rng,
    restore_rng,
)
from genrec.core.evaluation import BinaryCTREvaluator, TopKEvaluator

__all__ = [
    "TrainConfig", "TrainState", "TrainingEvents", "training_events", "TrainerEngine", "EngineResult",
    "BinaryCTREvaluator", "TopKEvaluator", "atomic_torch_save", "updates_per_epoch",
]


@dataclass
class TrainConfig:
    """Typed, serializable training configuration replacing flat 40-arg functions."""

    # Identity & paths
    model_name: str = "model"
    split: str = "default"
    evaluation_protocol: str = "leave_one_out"
    save_dir: str = "out/run"
    resume_from: Optional[str] = None

    # Optimization
    epochs: int = 100
    batch_size: int = 128
    eval_batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_accumulation_steps: int = 1
    max_grad_norm: Optional[float] = None

    # Selection & checkpointing
    do_eval: bool = True
    eval_every_epoch: int = 1
    eval_every_steps: int = 0
    eval_first_epoch: bool = False
    save_every_epoch: int = 0
    save_every_steps: int = 0
    save_final: bool = False
    patience: int = 10
    min_delta: float = 0.0
    monitor_metric: str = "Recall@10"
    monitor_mode: str = "max"  # "max" | "min" | "final"

    # Step-based scheduling & batch caps (used by seq2seq / LLM / generative trainers)
    scheduler_step_on: str = "epoch"  # "epoch" | "step"
    max_steps: int = 0
    max_train_batches: Optional[int] = None

    # Precision, seeding & logging
    amp: bool = False
    mixed_precision: str = "bf16"
    seed: int = 42
    deterministic: bool = False
    log_interval: int = 100
    wandb_logging: bool = False
    wandb_project: str = "genrec"
    wandb_run_name: Optional[str] = None
    extra_config: Dict[str, Any] = field(default_factory=dict)
    training_variant: Optional[str] = None
    loss_type: Optional[str] = None

    def __post_init__(self) -> None:
        if self.monitor_mode not in {"max", "min", "final"}:
            raise ValueError(f"monitor_mode must be 'max', 'min', or 'final', got {self.monitor_mode!r}")
        if self.scheduler_step_on not in {"epoch", "step"}:
            raise ValueError(f"scheduler_step_on must be 'epoch' or 'step', got {self.scheduler_step_on!r}")
        if self.epochs < 1 or self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("epochs, batch_size, and eval_batch_size must be positive")
        if self.gradient_accumulation_steps < 1 or self.log_interval < 1:
            raise ValueError("gradient_accumulation_steps and log_interval must be positive")
        if self.eval_every_epoch < 1:
            raise ValueError("eval_every_epoch must be positive")
        if self.save_every_epoch < 0:
            raise ValueError("save_every_epoch cannot be negative")
        if self.patience < 0 or self.min_delta < 0:
            raise ValueError("patience and min_delta must be non-negative")
        if self.max_steps < 0 or self.eval_every_steps < 0 or self.save_every_steps < 0:
            raise ValueError("max_steps, eval_every_steps, and save_every_steps cannot be negative")
        if self.max_train_batches is not None and self.max_train_batches < 1:
            raise ValueError("max_train_batches must be positive when provided")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        base = {k: v for k, v in data.items() if k in known}
        extra = {k: v for k, v in data.items() if k not in known}
        if extra:
            base["extra_config"] = {**base.get("extra_config", {}), **extra}
        return cls(**base)

    def is_better(self, value: float, best: float) -> bool:
        if self.monitor_mode == "max":
            return value > best + self.min_delta
        if self.monitor_mode == "min":
            return value <= best - self.min_delta
        return False

    def initial_best(self) -> float:
        return float("-inf") if self.monitor_mode == "max" else float("inf")


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


@dataclass
class EngineResult:
    """Structured return value from ``TrainerEngine.fit()``."""

    best_epoch: int
    best_valid_metric: Optional[float]
    valid_metrics: Optional[Dict[str, float]]
    test_metrics: Optional[Dict[str, float]]
    history: List[Dict[str, Any]]
    best_checkpoint: Optional[Path]
    elapsed_seconds: float
    best_step: int = -1
    global_step: int = 0


@dataclass(frozen=True)
class TrainingEvents:
    validate: bool
    select_final: bool
    save_latest: bool
    save_epoch: bool


def training_events(cfg, epoch, step, *, epoch_end, final, has_selection):
    """Choose events at an optimizer update. Step intervals override epoch intervals."""
    if cfg.eval_every_steps:
        due = (step > 0 and step % cfg.eval_every_steps == 0) or final
    else:
        due = epoch_end and (
            (epoch + 1) % cfg.eval_every_epoch == 0 or (epoch == 0 and cfg.eval_first_epoch)
        )
        # Short runs still need one validation selection, including a partial last epoch.
        due = due or (final and (not has_selection or not epoch_end))
    return TrainingEvents(
        validate=cfg.do_eval and cfg.monitor_mode != "final" and due,
        select_final=cfg.monitor_mode == "final" and final,
        save_latest=cfg.save_every_steps > 0 and (
            (step > 0 and step % cfg.save_every_steps == 0) or final
        ),
        save_epoch=epoch_end and cfg.save_every_epoch > 0 and (epoch + 1) % cfg.save_every_epoch == 0,
    )


@dataclass
class _Hooks:
    train_step: Callable
    evaluate: Optional[Callable]
    on_plateau: Optional[Callable]
    on_step_end: Optional[Callable]
    on_valid_end: Optional[Callable]
    on_epoch_end: Optional[Callable]


def _batches_per_epoch(loader, cap):
    try:
        length = len(loader)
    except TypeError:
        return cap
    return min(length, cap) if cap is not None else length


def updates_per_epoch(batches: int, accumulation: int) -> int:
    """Accelerate synchronizes a partial accumulation window at each epoch boundary."""
    if accumulation < 1 or batches < 1:
        raise ValueError("batches and accumulation must be positive")
    return math.ceil(batches / accumulation)


def _epoch_batches(loader, state: TrainState, acc, limit):
    """Reproduce the sampler order before restoring the RNG at the update boundary."""
    if state.batch_in_epoch and state.epoch_rng is None:
        raise ValueError("cannot replay a partial epoch without its initial RNG state")
    restore_rng(state.epoch_rng or state.rng_state, loader, acc)
    state.epoch_rng = capture_rng(loader, acc)
    sampler = loader if hasattr(loader, "set_epoch") else getattr(loader, "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(state.next_epoch)
    iterator = iter(loader)
    gradient_state = getattr(acc, "gradient_state", None)
    try:
        for _ in range(state.batch_in_epoch):
            try:
                next(iterator)
            except StopIteration as exc:
                raise ValueError("resumed batch offset exceeds the training loader length") from exc
        if state.batch_in_epoch:
            restore_rng(state.rng_state, loader, acc)
        state.rng_state = None
        for index, batch in enumerate(iterator, start=state.batch_in_epoch + 1):
            if index == limit and getattr(gradient_state, "active_dataloader", None) is loader:
                # A capped epoch must flush its last partial accumulation window too.
                loader.end_of_dataloader = True
            yield batch
            if index == limit:
                break
    finally:
        # DataLoaderShard normally removes itself after the final yield. A step
        # limit, early stop or exception skips that cleanup, leaking the active loader.
        if getattr(gradient_state, "active_dataloader", None) is loader and hasattr(loader, "end"):
            loader.end()


class _TrainingLoop:
    """Execute updates and selection. Checkpoint formats and test loaders stay outside."""

    def __init__(self, store, state, hooks, valid_loader, logger, epoch_length):
        self.store = store
        self.state = state
        self.hooks = hooks
        self.valid_loader = valid_loader
        self.logger = logger
        self.length = epoch_length
        self.cfg = store.config
        self.acc = store.accelerator
        self.directory = Path(self.cfg.save_dir)
        self.last_validation = self.last_save = -1

    def _train_batch(self, batch):
        import torch

        acc, cfg = self.acc, self.cfg
        model, optimizer, scheduler = self.store.model, self.store.optimizer, self.store.scheduler
        state = self.state
        updated = False
        with acc.accumulate(model):
            loss = self.hooks.train_step(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch={state.next_epoch} step={state.global_step}")
            acc.backward(loss)
            if acc.sync_gradients:
                if cfg.max_grad_norm is not None:
                    acc.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                updated = not getattr(acc, "optimizer_step_was_skipped", False)
                if updated and scheduler is not None and cfg.scheduler_step_on == "step":
                    scheduler.step()
                optimizer.zero_grad()

        loss_value = float(loss.detach())
        state.epoch_loss += loss_value
        state.batch_in_epoch += 1
        if updated:
            state.global_step += 1
            if self.hooks.on_step_end is not None:
                self.hooks.on_step_end(state.next_epoch, state.global_step, loss_value)
            if state.global_step % cfg.log_interval == 0 and acc.is_main_process:
                _write_json_atomic(self.directory / "progress.json", {
                    "stage": "training", "epoch": state.next_epoch, "step": state.global_step,
                    "batch": state.batch_in_epoch, "train_loss": state.epoch_loss / state.batch_in_epoch,
                })
                if cfg.wandb_logging:
                    import wandb
                    wandb.log({"global_step": state.global_step, "train/loss": loss_value,
                               "train/lr": float(optimizer.param_groups[0]["lr"])})
        return updated

    def _validate(self, epoch, row):
        state, cfg = self.state, self.cfg
        step = state.global_step
        metrics = self.hooks.evaluate(self.store.model, self.valid_loader, self.acc)
        score = float(metrics[cfg.monitor_metric])
        if not math.isfinite(score):
            raise FloatingPointError(f"non-finite validation {cfg.monitor_metric} at step {step}")
        self.last_validation = step
        row["validation"] = dict(metrics)
        row.setdefault("validations", []).append({"step": step, "metrics": dict(metrics)})
        selected = cfg.is_better(score, state.best_metric)
        if selected:
            state.select(epoch, metrics, score)
        else:
            state.wait += 1
            if self.hooks.on_plateau is not None:
                self.hooks.on_plateau(self.store.optimizer, state.wait)
        if self.acc.is_main_process:
            self.logger.info("epoch=%d step=%d valid=%s best_epoch=%d wait=%d",
                             epoch, step, metrics, state.best_epoch, state.wait)
            if cfg.wandb_logging:
                import wandb
                wandb.log({"epoch": epoch, "global_step": step,
                           **{f"eval/{key}": value for key, value in metrics.items()}})
        if self.hooks.on_valid_end is not None:
            self.hooks.on_valid_end(epoch, step, metrics, selected)
        self.store.model.train()
        if selected:
            self.store.save("best", epoch, state)
        return cfg.patience > 0 and state.wait >= cfg.patience

    def _dispatch(self, epoch, row, *, epoch_end, final):
        state, cfg = self.state, self.cfg
        events = training_events(cfg, epoch, state.global_step, epoch_end=epoch_end,
                                 final=final, has_selection=state.best_epoch >= 0)
        stop = False
        if events.select_final:
            state.select(epoch)
            self.store.save("best", epoch, state)
        elif (events.validate and self.last_validation != state.global_step
              and self.valid_loader is not None and self.hooks.evaluate is not None):
            stop = self._validate(epoch, row)
        if events.save_epoch:
            self.store.save(f"epoch_{epoch}", epoch, state)
        if (events.save_latest or (stop and cfg.save_every_steps)) and self.last_save != state.global_step:
            self.store.save("latest", epoch, state)
            self.last_save = state.global_step
        return stop

    def _epoch(self):
        state, cfg = self.state, self.cfg
        epoch = state.next_epoch
        row = {"epoch": epoch}
        started = time.monotonic()
        self.store.model.train()
        stop = reached_limit = False
        initial_step = state.global_step
        with closing(_epoch_batches(self.store.loader, state, self.acc, cfg.max_train_batches)) as batches:
            for batch in batches:
                if not self._train_batch(batch):
                    continue
                reached_limit = cfg.max_steps > 0 and state.global_step >= cfg.max_steps
                if reached_limit:
                    break
                if state.batch_in_epoch == self.length:
                    continue  # Dispatch once, after the epoch scheduler.
                if cfg.eval_every_steps or cfg.save_every_steps:
                    stop = self._dispatch(epoch, row, epoch_end=False, final=False)
                    if stop:
                        break

        if not state.batch_in_epoch:
            raise ValueError("empty training loader")
        epoch_end = not (stop or reached_limit) or state.batch_in_epoch == self.length
        final = reached_limit or (not cfg.max_steps and epoch + 1 >= cfg.epochs)
        row["train_loss"] = state.epoch_loss / state.batch_in_epoch
        if epoch_end:
            if self.store.scheduler is not None and cfg.scheduler_step_on == "epoch":
                self.store.scheduler.step()
            state.next_epoch = epoch + 1
            state.epoch_rng = None
            state.batch_in_epoch = 0
            state.epoch_loss = 0.0
        if not stop:
            stop = self._dispatch(epoch, row, epoch_end=epoch_end, final=final)
        if cfg.max_steps and state.global_step == initial_step and not stop:
            raise RuntimeError("no optimizer updates in a full epoch with max_steps enabled")
        row.update(step=state.global_step, lr=float(self.store.optimizer.param_groups[0]["lr"]),
                   epoch_seconds=time.monotonic() - started, epoch_complete=epoch_end)
        if self.hooks.on_epoch_end is not None:
            self.hooks.on_epoch_end(epoch, row)
        if stop and self.acc.is_main_process:
            self.logger.info("Early stopping at epoch %d step %d", epoch, state.global_step)
        return row, stop or final

    def run(self):
        state, cfg = self.state, self.cfg
        history = []
        if self.acc.is_main_process:
            _write_json_atomic(self.directory / "progress.json", {"stage": "starting", "seed": cfg.seed})
        while (state.global_step < cfg.max_steps if cfg.max_steps else state.next_epoch < cfg.epochs):
            row, done = self._epoch()
            history.append(row)
            if self.acc.is_main_process:
                self.logger.info("epoch=%d step=%d loss=%.6f", row["epoch"], row["step"], row["train_loss"])
                _write_json_atomic(self.directory / "metrics-by-epoch.json", history)
                _write_json_atomic(self.directory / "progress.json", {"stage": "epoch_complete", **row})
            self.acc.wait_for_everyone()
            if done:
                break
        if cfg.save_final and history:
            self.store.save("final", history[-1]["epoch"], state)
        return history


class TrainerEngine:
    """Shared distributed-safe training, validation, checkpointing, and test loop."""

    def __init__(
        self,
        config: TrainConfig,
        accelerator: Any,
        logger: Any,
        *,
        best_filename: str = "checkpoint_best.pt",
    ) -> None:
        self.config = config
        self.accelerator = accelerator
        self.logger = logger
        self.output_dir = Path(config.save_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_checkpoint_path = self.output_dir / best_filename

    def record_results(
        self,
        test_metrics: Optional[Dict[str, float]],
        *,
        best_epoch: int,
        best_metric: Optional[float],
        best_valid: Optional[Dict[str, float]],
        best_step: int = -1,
        saved_ckpt: Optional[Path] = None,
        elapsed: float = 0.0,
        results_extra: Optional[Dict[str, Any]] = None,
        run_config: Optional[Dict[str, Any]] = None,
        save_results: bool = True,
    ) -> None:
        """Log test metrics, persist ``results.json`` & ``progress.json``, and finish WandB."""
        import torch

        from genrec.trainers.trainer_utils import file_sha256, save_run_results

        cfg = self.config
        if not self.accelerator.is_main_process:
            return
        if test_metrics is not None:
            self.logger.info("Test Results: %s", test_metrics)
            if cfg.wandb_logging:
                import wandb
                wandb.log({f"test/{k}": v for k, v in test_metrics.items()})
                wandb.finish()
            if save_results:
                extra = dict(results_extra or {})
                extra.setdefault("best_epoch", best_epoch)
                if best_step >= 0:
                    extra.setdefault("best_step", best_step)
                extra.setdefault("elapsed_seconds", elapsed)
                if saved_ckpt is not None and Path(saved_ckpt).is_file():
                    extra.setdefault("checkpoint_sha256", file_sha256(str(saved_ckpt)))
                if torch.cuda.is_available():
                    extra.setdefault("peak_cuda_memory_bytes", torch.cuda.max_memory_allocated())
                else:
                    extra.setdefault("peak_cuda_memory_bytes", None)
                if best_valid is not None and best_metric is not None:
                    extra.setdefault(f"best_valid_{cfg.monitor_metric.lower()}", best_metric)
                save_run_results(
                    save_dir=str(self.output_dir),
                    model=cfg.model_name,
                    split=cfg.split,
                    seed=cfg.seed,
                    metrics=test_metrics,
                    config=run_config if run_config is not None else cfg.to_dict(),
                    extra=extra,
                )
            _write_json_atomic(self.output_dir / "progress.json", {"stage": "completed", "test": test_metrics})
        elif cfg.wandb_logging:
            import wandb
            wandb.finish()

    def fit(
        self,
        model: Any,
        optimizer: Any,
        train_loader: Any,
        train_step_fn: Callable[[Any, Any], Any],
        valid_loader: Any = None,
        test_loader: Any = None,
        test_loader_factory: Optional[Callable[[], Any]] = None,
        eval_fn: Optional[Callable[[Any, Any, Any], Dict[str, float]]] = None,
        scheduler: Any = None,
        on_plateau: Optional[Callable[[Any, int], None]] = None,
        on_step_end: Optional[Callable[[int, int, float], None]] = None,
        on_valid_end: Optional[Callable[[int, int, Dict[str, float], bool], None]] = None,
        on_epoch_end: Optional[Callable[[int, Dict[str, Any]], None]] = None,
        save_checkpoint_fn: Optional[Callable[[str, int, Any, Dict[str, Any]], Optional[Path]]] = None,
        load_best_fn: Optional[Callable[[Any], None]] = None,
        initial_state: Optional[Dict[str, Any]] = None,
        checkpoint_extra: Optional[Dict[str, Any]] = None,
        results_extra: Optional[Dict[str, Any]] = None,
        results_extra_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        run_config: Optional[Dict[str, Any]] = None,
        save_results: bool = True,
    ) -> EngineResult:
        """Train, restore the selected model on every rank, then open the test set."""
        cfg, acc = self.config, self.accelerator
        started = time.monotonic()
        length = _batches_per_epoch(train_loader, cfg.max_train_batches)
        steps_per_epoch = updates_per_epoch(length, cfg.gradient_accumulation_steps) if length else None
        store = CheckpointStore(
            cfg, acc, model, optimizer, scheduler, train_loader, best_path=self.best_checkpoint_path,
            save_fn=save_checkpoint_fn, load_fn=load_best_fn, extra=checkpoint_extra,
        )
        state = store.resume(initial_state, steps_per_epoch=steps_per_epoch)
        hooks = _Hooks(train_step_fn, eval_fn, on_plateau, on_step_end, on_valid_end, on_epoch_end)
        history = _TrainingLoop(store, state, hooks, valid_loader, self.logger, length).run()

        test_metrics = None
        needs_selection = cfg.do_eval or cfg.monitor_mode == "final"
        has_test = eval_fn is not None and (test_loader is not None or test_loader_factory is not None)
        acc.wait_for_everyone()
        if needs_selection and state.best_epoch >= 0:
            store.load_selected(state)
        elif needs_selection and has_test:
            raise RuntimeError("no best checkpoint selected before test evaluation")
        acc.wait_for_everyone()
        if needs_selection and has_test:
            active_test = test_loader_factory() if test_loader_factory is not None else test_loader
            if active_test is not None:
                test_metrics = eval_fn(model, active_test, acc)

        elapsed = time.monotonic() - started
        best_metric = state.best_metric if state.valid_metrics is not None else None
        if save_results:
            extra = dict(results_extra or {})
            if results_extra_fn is not None and acc.is_main_process:
                extra.update(results_extra_fn())
            self.record_results(
                test_metrics, best_epoch=state.best_epoch, best_metric=best_metric,
                best_valid=state.valid_metrics, best_step=state.best_step,
                saved_ckpt=state.best_checkpoint, elapsed=elapsed,
                results_extra=extra, run_config=run_config,
            )
        acc.wait_for_everyone()
        return EngineResult(
            best_epoch=state.best_epoch, best_valid_metric=best_metric, valid_metrics=state.valid_metrics,
            test_metrics=test_metrics, history=history, best_checkpoint=state.best_checkpoint,
            elapsed_seconds=elapsed, best_step=state.best_step, global_step=state.global_step,
        )
