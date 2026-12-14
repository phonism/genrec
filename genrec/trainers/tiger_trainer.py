"""
TIGER trainer (HF T5-based).

Pipeline:
- Flat offset-encoded codebook tokens (token = code + codebook_idx * codebook_size + 1).
- HF T5ForConditionalGeneration via genrec.models.tiger.Tiger.
- Plain Adam (default), Adafactor, cosine, or constant-then-inverse-sqrt schedule.
- Uses the unified :class:`TrainerEngine` and vectorized :class:`TopKEvaluator`.
"""

import math
from functools import partial
from pathlib import Path
from typing import Any, Dict, List

import gin
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LambdaLR,
    LinearLR,
    SequentialLR,
)
from tqdm import tqdm
from transformers import Adafactor

from genrec.core.engine import TopKEvaluator, TrainConfig, TrainerEngine, atomic_torch_save
from genrec.data.schemas import SeqData
from genrec.models.tiger import Tiger
from genrec.modules.metrics import SemanticIdItemMapper, TopKAccumulator
from genrec.modules.utils import get_run_split, parse_config, setup_logger
from genrec.trainers.loaders import SequenceEvalLoaders, make_dataloader
from genrec.trainers.trainer_utils import file_sha256, set_seed, setup_accelerator, setup_wandb


def t5_collate(
    batch: List[SeqData],
    codebook_size: int = 256,
    sem_id_dim: int = 3,
    max_history_tokens: int = 60,  # max_seq_len * sem_id_dim (e.g. 20*3=60)
    include_user_token: bool = False,
    num_user_tokens: int = 2000,
    padding_side: str = "left",
) -> Dict[str, torch.Tensor]:
    """
    Convert SeqData to flat T5 format with offset encoding.

    Offset encoding: token = code + codebook_idx * codebook_size + 1
    (0 is reserved for padding)
    """
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be 'left' or 'right'")
    if include_user_token and num_user_tokens <= 0:
        raise ValueError("num_user_tokens must be positive when user tokens are enabled")

    B = len(batch)
    total_input_tokens = max_history_tokens + int(include_user_token)

    input_ids = torch.zeros(B, total_input_tokens, dtype=torch.long)
    attention_mask = torch.zeros(B, total_input_tokens, dtype=torch.long)
    label_list = []

    for i, sample in enumerate(batch):
        raw_ids = sample.item_ids  # flat list: [c0, c1, c2, c0, c1, c2, ...]
        if len(raw_ids) % sem_id_dim:
            raise ValueError(
                "flattened history length must be divisible by sem_id_dim: "
                f"len={len(raw_ids)}, sem_id_dim={sem_id_dim}"
            )
        if any(code < 0 or code >= codebook_size for code in raw_ids):
            raise ValueError("history contains a code outside the codebook range")
        offset_ids = [
            code + (j % sem_id_dim) * codebook_size + 1
            for j, code in enumerate(raw_ids)
        ]

        if len(offset_ids) > max_history_tokens:
            offset_ids = offset_ids[-max_history_tokens:]

        sequence_ids = offset_ids
        if include_user_token:
            # SID tokens occupy [1, codebook_size * sem_id_dim]. User tokens
            # use the following, disjoint range, matching TIGER's 1024 + 2000
            # vocabulary layout for 4x256 item IDs.
            user_token = (
                codebook_size * sem_id_dim
                + 1
                + int(sample.user_id) % num_user_tokens
            )
            sequence_ids = [user_token] + sequence_ids

        L = len(sequence_ids)
        start = total_input_tokens - L if padding_side == "left" else 0
        end = start + L
        input_ids[i, start:end] = torch.tensor(sequence_ids, dtype=torch.long)
        attention_mask[i, start:end] = 1

        target_ids = sample.target_ids
        if len(target_ids) != sem_id_dim:
            raise ValueError(
                "target SID width must equal sem_id_dim: "
                f"len={len(target_ids)}, sem_id_dim={sem_id_dim}"
            )
        if any(code < 0 or code >= codebook_size for code in target_ids):
            raise ValueError("target contains a code outside the codebook range")
        offset_target = [
            code + (j % sem_id_dim) * codebook_size + 1
            for j, code in enumerate(target_ids)
        ]
        label_list.append(offset_target)

    labels = torch.tensor(label_list, dtype=torch.long)
    raw_targets = torch.tensor([s.target_ids for s in batch], dtype=torch.long)
    target_items = torch.tensor([s.target_item for s in batch], dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "raw_targets": raw_targets,
        "target_items": target_items,
    }


def inverse_sqrt_lr_lambda(step: int, warmup_steps: int) -> float:
    """TIGER schedule: constant through warmup, then inverse square root."""
    if warmup_steps <= 0:
        raise ValueError("warmup_steps must be positive for inverse_sqrt")
    effective_step = max(step, 1)
    if effective_step <= warmup_steps:
        return 1.0
    return math.sqrt(warmup_steps / effective_step)


def calculate_pos_index(preds, labels, maxk=20):
    """Calculate position index of ground truth in predictions (vectorized)."""
    labels_expanded = labels.unsqueeze(1).expand_as(preds)  # (B, maxk, seq_len)
    match = (preds == labels_expanded).all(dim=-1)  # (B, maxk)
    first_match_mask = match.int().cumsum(dim=1) == 1
    return match & first_match_mask


def recall_at_k(pos_index, k):
    return pos_index[:, :k].sum(dim=1).float().mean().item()


def ndcg_at_k(pos_index, k):
    ranks = torch.arange(1, pos_index.shape[-1] + 1).float()
    dcg = 1.0 / torch.log2(ranks + 1)
    dcg = torch.where(pos_index, dcg, torch.tensor(0.0))
    return dcg[:, :k].sum(dim=1).mean().item()


@gin.configurable
def train(
    epochs=200,
    max_steps=0,
    batch_size=256,
    infer_batch_size=96,
    learning_rate=1e-4,
    weight_decay=0.0,
    dataset_folder="dataset/amazon",
    save_dir_root="out/tiger/",
    dataset=None,
    wandb_logging=True,
    wandb_project="tiger_training",
    wandb_log_interval=10,
    # Model config
    num_layers=4,
    num_decoder_layers=4,
    d_model=128,
    d_ff=1024,
    num_heads=6,
    d_kv=64,
    dropout_rate=0.1,
    feed_forward_proj="relu",
    # Data config
    codebook_size=256,
    sem_id_dim=3,
    max_seq_len=20,
    include_user_token=False,
    num_user_tokens=2000,
    padding_side="left",
    pretrained_rqvae_path="./out/tiger/amazon/{split}/rqvae/checkpoint_epoch_4999.pt",
    # Scheduler config
    optimizer_name="adam",
    lr_schedule="none",  # "none", "cosine", or "inverse_sqrt"
    num_warmup_steps=0,
    z_loss=0.0,
    # Eval config
    beam_size=30,
    early_stop_patience=10,
    eval_test_every_epoch=2,
    eval_valid_every_n_epochs=1,
    eval_every_steps=0,
    test_during_training=False,
    resume_from_checkpoint=None,
    save_training_state_every_steps=0,
    seed=42,
    num_workers=4,
):
    _run_config = dict(locals())
    _run_config["step_schedule"] = "optimizer_step"
    logger = setup_logger(save_dir_root, name="tiger")
    set_seed(seed)
    accelerator = setup_accelerator(amp=False)
    if accelerator.num_processes != 1:
        raise ValueError("TIGER currently supports single-process training only")
    device = accelerator.device

    if sem_id_dim <= 0 or codebook_size <= 0:
        raise ValueError("sem_id_dim and codebook_size must be positive")
    if include_user_token and num_user_tokens <= 0:
        raise ValueError("num_user_tokens must be positive when user tokens are enabled")
    if max_steps < 0 or eval_every_steps < 0 or save_training_state_every_steps < 0:
        raise ValueError(
            "max_steps, eval_every_steps and save_training_state_every_steps "
            "cannot be negative"
        )

    vocab_size = (
        codebook_size * sem_id_dim
        + (num_user_tokens if include_user_token else 0)
        + 1
    )

    model_config = {
        "num_layers": num_layers,
        "num_decoder_layers": num_decoder_layers,
        "d_model": d_model,
        "d_ff": d_ff,
        "num_heads": num_heads,
        "d_kv": d_kv,
        "dropout_rate": dropout_rate,
        "vocab_size": vocab_size,
        "pad_token_id": 0,
        "eos_token_id": 0,
        "feed_forward_proj": feed_forward_proj,
        "sem_id_dim": sem_id_dim,
    }

    if wandb_logging and accelerator.is_main_process:
        import wandb

        setup_wandb(
            project=wandb_project,
            config={
                **model_config,
                "lr": learning_rate,
                "batch_size": batch_size,
                "max_seq_len": max_seq_len,
                "beam_size": beam_size,
            },
        )

    # Load datasets
    ds_kwargs = dict(
        root=dataset_folder, max_seq_len=max_seq_len,
        pretrained_rqvae_path=pretrained_rqvae_path,
    )
    train_dataset = dataset(train_test_split="train", **ds_kwargs)
    _run_config["evaluation_protocol"] = train_dataset.evaluation_protocol

    observed_sid_dim = len(train_dataset.sem_ids_list[0])
    if observed_sid_dim != sem_id_dim:
        raise ValueError(
            "dataset/model Semantic ID width mismatch: "
            f"dataset={observed_sid_dim}, train.sem_id_dim={sem_id_dim}. "
            "When add_disambiguation=True, sem_id_dim must include the suffix."
        )
    item_mapper = SemanticIdItemMapper.from_dataset(train_dataset)
    raw_mapper = SemanticIdItemMapper(
        getattr(train_dataset, "raw_sem_ids_list", train_dataset.sem_ids_list)
    )
    logger.info(
        "Raw RQ SID collisions: unique=%d/%d, collision_rate=%.2f%%, max_group=%d",
        raw_mapper.num_unique_sids, raw_mapper.num_items,
        100.0 * raw_mapper.collision_rate, raw_mapper.max_collision_group,
    )
    logger.info(
        "Final SID resolver: unique=%d/%d, collision_rate=%.2f%%, max_group=%d",
        item_mapper.num_unique_sids, item_mapper.num_items,
        100.0 * item_mapper.collision_rate, item_mapper.max_collision_group,
    )

    max_history_tokens = max_seq_len * sem_id_dim
    collate_fn = partial(
        t5_collate, codebook_size=codebook_size,
        sem_id_dim=sem_id_dim, max_history_tokens=max_history_tokens,
        include_user_token=include_user_token,
        num_user_tokens=num_user_tokens,
        padding_side=padding_side,
    )

    train_loader = make_dataloader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True, collate_fn=collate_fn,
    )
    # TIGER handles device transfers explicitly and requires a single process.
    eval_loaders = SequenceEvalLoaders(
        train_dataset, dataset, ds_kwargs, collate_fn, infer_batch_size, num_workers,
    )
    valid_loader = eval_loaders.valid()
    legacy_test_loader = eval_loaders.test() if test_during_training else None
    logger.info(
        "Train: %d batches, Valid: %d, Test: %s",
        len(train_loader), len(valid_loader),
        len(legacy_test_loader) if legacy_test_loader is not None else "deferred(one-shot)",
    )

    # Model & optimizer
    model = Tiger(model_config).to(device)
    total_params, emb_params = model.num_parameters
    logger.info(f"Device: {device}, Params: {total_params:,} (emb: {emb_params:,})")

    if optimizer_name == "adam":
        optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == "adafactor":
        optimizer = Adafactor(
            model.parameters(),
            lr=learning_rate,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=None,
            weight_decay=weight_decay,
            scale_parameter=True,
            relative_step=False,
            warmup_init=False,
        )
    else:
        raise ValueError(f"unsupported optimizer_name={optimizer_name!r}")

    scheduler = None
    planned_steps = max_steps if max_steps > 0 else len(train_loader) * epochs
    if lr_schedule == "cosine" and planned_steps > 0:
        if num_warmup_steps > 0:
            warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=num_warmup_steps)
            cosine_scheduler = CosineAnnealingLR(
                optimizer, T_max=max(planned_steps - num_warmup_steps, 1)
            )
            scheduler = SequentialLR(optimizer, [warmup_scheduler, cosine_scheduler], milestones=[num_warmup_steps])
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=planned_steps)
        logger.info("Using cosine schedule, warmup=%d, total_steps=%d", num_warmup_steps, planned_steps)
    elif lr_schedule == "inverse_sqrt":
        if num_warmup_steps <= 0:
            raise ValueError("inverse_sqrt requires num_warmup_steps > 0")
        scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda step: inverse_sqrt_lr_lambda(step, num_warmup_steps),
        )
        logger.info(
            "Using constant-then-inverse-sqrt schedule, base_lr=%g, constant_steps=%d, total_steps=%d",
            learning_rate, num_warmup_steps, planned_steps,
        )
    elif lr_schedule == "none":
        logger.info("Using plain Adam, no scheduler")
    else:
        raise ValueError(f"unsupported lr_schedule={lr_schedule!r}")

    # Diagnostics tracked across validation and one-shot test
    diag_state: Dict[str, Any] = {
        "last_sid_metrics": {},
        "last_diagnostics": {},
        "best_valid_metrics": {},
        "best_valid_sid_metrics": {},
        "best_valid_diagnostics": {},
        "best_test_metrics": {},
        "best_test_sid_metrics": {},
    }

    out_dir = Path(save_dir_root)
    best_path = out_dir / "best_model.pt"
    selected_path = None
    selected_digest = None
    initial_state = None
    if resume_from_checkpoint:
        source = Path(resume_from_checkpoint)
        state = torch.load(source, map_location="cpu", weights_only=False)
        if "optimizer" not in state or "model" not in state:
            raise ValueError("TIGER resume requires latest_training_state.pt with optimizer state")
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        if scheduler is not None and state.get("scheduler") is not None:
            scheduler.load_state_dict(state.pop("scheduler"))
        for key in ("best_valid_metrics", "best_valid_sid_metrics", "best_valid_diagnostics",
                    "best_test_metrics", "best_test_sid_metrics"):
            diag_state[key] = dict(state.get(key, {}))
        # Preserve the original step-format checkpoints, which referenced a sibling best model.
        if state.get("best_epoch", -1) >= 0:
            selected_path = source.parent / (state.get("best_checkpoint") or best_path.name)
            selected_digest = state.get("best_sha256")
            state["best_checkpoint"] = selected_path
        state.setdefault("best_metric", state.get("best_valid_recall10", float("-inf")))
        state.setdefault("valid_metrics", diag_state["best_valid_metrics"] or None)
        initial_state = state
        logger.info("Resuming %s at step %d", source, state.get("global_step", 0))

    @torch.no_grad()
    def evaluate_loader(mdl, loader, acc, desc="Eval"):
        mdl.eval()
        raw_mdl = acc.unwrap_model(mdl) if hasattr(acc, "unwrap_model") else mdl
        item_eval = TopKEvaluator(ks=(5, 10))
        sid_acc = TopKAccumulator(ks=[5, 10])
        total_generated = 0
        valid_generated = 0
        coverage_at_5 = 0
        coverage_at_10 = 0
        total_examples = 0

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for batch in tqdm(loader, desc=desc, disable=not getattr(acc, "is_main_process", True)):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"]
                target_items = batch["target_items"]
                if (target_items < 0).any():
                    raise ValueError("TIGER eval batch is missing raw target item IDs")
                B_cur = input_ids.size(0)

                preds = raw_mdl.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    num_beams=beam_size,
                )
                preds = preds[:, 1:].reshape(B_cur, beam_size, -1).cpu()
                sid_acc.accumulate(labels, preds)

                raw_pred_sids = preds.clone()
                for codebook_idx in range(sem_id_dim):
                    raw_pred_sids[:, :, codebook_idx] -= codebook_idx * codebook_size + 1
                pred_items = item_mapper.map_predictions(raw_pred_sids)
                raw_rows = raw_pred_sids.tolist()
                total_generated += B_cur * beam_size
                valid_generated += sum(
                    tuple(int(v) for v in sid) in item_mapper.sid_to_item
                    for row in raw_rows
                    for sid in row
                )
                valid_per_row = pred_items.ne(item_mapper.padding_item_id).sum(1)
                coverage_at_5 += valid_per_row.ge(5).sum().item()
                coverage_at_10 += valid_per_row.ge(10).sum().item()
                total_examples += B_cur
                item_eval.update(target_items, pred_items)

        item_eval.sync(acc)
        metrics = item_eval.compute()
        sid_metrics = sid_acc.reduce()
        diagnostics = {
            "invalid_sid_rate": (1.0 - valid_generated / total_generated) if total_generated else 0.0,
            "valid_candidates_at_least_5_rate": coverage_at_5 / total_examples if total_examples else 0.0,
            "valid_candidates_at_least_10_rate": coverage_at_10 / total_examples if total_examples else 0.0,
        }
        diag_state["last_sid_metrics"] = sid_metrics
        diag_state["last_diagnostics"] = diagnostics
        logger.info(f"{desc} SID-level pre-dedup diagnostic (not directly comparable): {sid_metrics}")
        logger.info(f"{desc} generation diagnostics: {diagnostics}")
        mdl.train()
        return metrics

    def train_step(mdl, batch):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        loss, logits = mdl(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        if z_loss:
            log_z = torch.logsumexp(logits.float(), dim=-1)
            loss = loss + z_loss * log_z.square().mean()
        return loss

    def save_ckpt(tag, epoch, mdl, meta):
        nonlocal selected_path, selected_digest
        if not accelerator.is_main_process:
            return None
        raw_mdl = accelerator.unwrap_model(mdl)
        if tag == "best":
            atomic_torch_save(raw_mdl.state_dict(), best_path)
            selected_path = best_path
            selected_digest = file_sha256(str(best_path))
            logger.info(
                "New best Valid R@10=%.4f at epoch %d, step %d",
                meta["best_metric"], epoch, meta["global_step"],
            )
            return best_path
        if tag == "latest":
            target = out_dir / "latest_training_state.pt"
            atomic_torch_save(
                {
                    **meta,
                    "model": raw_mdl.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "best_sha256": selected_digest,
                    "best_valid_recall10": meta["best_metric"],
                    "best_test_metrics": diag_state["best_test_metrics"],
                    "best_test_sid_metrics": diag_state["best_test_sid_metrics"],
                    "best_valid_metrics": diag_state["best_valid_metrics"],
                    "best_valid_sid_metrics": diag_state["best_valid_sid_metrics"],
                    "best_valid_diagnostics": diag_state["best_valid_diagnostics"],
                    "model_config": model_config,
                },
                target,
            )
            logger.info("Saved resumable training state at epoch %d, step %d", epoch, meta["global_step"])
            return target
        return None

    def load_best(mdl):
        if selected_path is None or not selected_path.is_file():
            raise RuntimeError(f"missing selected TIGER best checkpoint: {selected_path}")
        if selected_digest and file_sha256(str(selected_path)) != selected_digest:
            raise RuntimeError(f"selected TIGER best checkpoint was replaced: {selected_path}")
        accelerator.unwrap_model(mdl).load_state_dict(
            torch.load(selected_path, map_location="cpu", weights_only=True)
        )

    def on_valid_end(epoch, step, valid_metrics, is_best):
        if is_best:
            diag_state["best_valid_metrics"] = dict(valid_metrics)
            diag_state["best_valid_sid_metrics"] = dict(diag_state["last_sid_metrics"])
            diag_state["best_valid_diagnostics"] = dict(diag_state["last_diagnostics"])
            if legacy_test_loader is not None:
                t_metrics = evaluate_loader(model, legacy_test_loader, accelerator, desc=f"Test (step {step})")
                diag_state["best_test_metrics"] = dict(t_metrics)
                diag_state["best_test_sid_metrics"] = dict(diag_state["last_sid_metrics"])
                if wandb_logging and accelerator.is_main_process:
                    wandb.log({"epoch": epoch, "step": step, **{f"eval/test_{k}": v for k, v in t_metrics.items()}})
        elif (
            legacy_test_loader is not None
            and eval_test_every_epoch > 0
            and (epoch + 1) % eval_test_every_epoch == 0
        ):
            t_metrics = evaluate_loader(model, legacy_test_loader, accelerator, desc=f"Test (step {step})")
            if wandb_logging and accelerator.is_main_process:
                wandb.log({"epoch": epoch, "step": step, **{f"eval/test_{k}": v for k, v in t_metrics.items()}})

    def build_results_extra(test_metrics_final):
        test_sid = (
            diag_state["best_test_sid_metrics"]
            if test_during_training
            else diag_state["last_sid_metrics"]
        )
        return {
            "best_valid_metrics": diag_state["best_valid_metrics"],
            "best_valid_sid_metrics": diag_state["best_valid_sid_metrics"],
            "best_valid_generation_diagnostics": diag_state["best_valid_diagnostics"],
            "evaluation_level": "item",
            "result_scope": "test" if test_metrics_final else "validation_only",
            "raw_sid_collision_rate": raw_mapper.collision_rate,
            "final_sid_collision_rate": item_mapper.collision_rate,
            "sid_resolution": (
                "unique_suffix" if item_mapper.collision_rate == 0.0 else "most_popular_training_only"
            ),
            "sid_reference_metrics": test_sid,
        }

    cfg = TrainConfig(
        model_name="tiger",
        split=get_run_split(),
        evaluation_protocol=train_dataset.evaluation_protocol,
        save_dir=save_dir_root,
        epochs=epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        eval_batch_size=infer_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        do_eval=True,
        eval_every_epoch=eval_valid_every_n_epochs,
        eval_every_steps=eval_every_steps,
        eval_first_epoch=(eval_every_steps == 0),
        save_every_steps=save_training_state_every_steps,
        patience=early_stop_patience,
        monitor_metric="Recall@10",
        monitor_mode="max",
        scheduler_step_on="step",
        amp=False,
        seed=seed,
        log_interval=wandb_log_interval,
        wandb_logging=wandb_logging,
        wandb_project=wandb_project,
    )
    engine = TrainerEngine(cfg, accelerator, logger)
    result = engine.fit(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader_factory=None if test_during_training else eval_loaders.test,
        train_step_fn=train_step,
        eval_fn=lambda m, dl, acc: evaluate_loader(m, dl, acc, desc="Eval"),
        scheduler=scheduler,
        on_valid_end=on_valid_end,
        save_checkpoint_fn=save_ckpt,
        load_best_fn=load_best,
        initial_state=initial_state,
        run_config=_run_config,
        save_results=False,
    )

    if test_during_training and not diag_state["best_test_metrics"]:
        diag_state["best_test_metrics"] = evaluate_loader(model, legacy_test_loader, accelerator, desc="Test")
        diag_state["best_test_sid_metrics"] = dict(diag_state["last_sid_metrics"])
    final_test_metrics = (
        diag_state["best_test_metrics"] if test_during_training else (result.test_metrics or {})
    )
    engine.record_results(
        final_test_metrics,
        best_epoch=result.best_epoch,
        best_metric=result.best_valid_metric,
        best_valid=result.valid_metrics,
        best_step=result.best_step,
        saved_ckpt=result.best_checkpoint,
        elapsed=result.elapsed_seconds,
        results_extra=build_results_extra(final_test_metrics),
        run_config=_run_config,
        save_results=True,
    )


if __name__ == "__main__":
    parse_config()
    train()
