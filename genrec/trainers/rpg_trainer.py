"""
RPG Trainer - Recommendation with Parallel Generation (Meta, KDD 2025)

Trains a GPT-2 backbone with parallel ResBlock prediction heads using
OPQ-quantized semantic IDs. Supports graph-constrained decoding at test time.
Uses the unified :class:`TrainerEngine` and vectorized :class:`TopKEvaluator`.
"""
from functools import partial
from pathlib import Path

import gin
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_cosine_schedule_with_warmup

from genrec.core.engine import TopKEvaluator, TrainConfig, TrainerEngine, atomic_torch_save
from genrec.data.amazon_rpg import (
    AmazonRPGDataset,
    rpg_eval_collate_fn,
    rpg_train_collate_fn,
)
from genrec.models.rpg import RPGModel
from genrec.modules.utils import get_run_split, parse_config, setup_logger
from genrec.trainers.loaders import SequenceEvalLoaders, make_dataloader
from genrec.trainers.trainer_utils import (
    log_training_info,
    set_seed,
    setup_accelerator,
    setup_wandb,
)


@torch.no_grad()
def evaluate(model, dataloader, accelerator, top_ks=(1, 5, 10), use_graph=False):
    """Evaluate RPG model with vectorized Recall@K and NDCG@K across all ranks."""
    model.eval()
    device = accelerator.device
    raw_model = accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
    evaluator = TopKEvaluator(ks=top_ks)
    max_k = max(top_ks)

    raw_model.use_graph_decoding = use_graph
    try:
        for data in tqdm(
            dataloader,
            desc="Evaluating",
            disable=not getattr(accelerator, "is_main_process", True),
        ):
            input_ids = data["input_ids"].to(device)
            attention_mask = data["attention_mask"].to(device)
            seq_lens = data["seq_lens"].to(device)
            labels = data["labels"].to(device)  # [B, 1]

            preds = raw_model.generate(
                input_ids, attention_mask, seq_lens, n_return=max_k
            )
            if isinstance(preds, tuple):
                preds, _ = preds  # Discard visited counts from graph decoding

            preds = preds.squeeze(-1)  # [B, max_k]
            targets = labels.squeeze(-1)  # [B]
            evaluator.update(targets, preds, accelerator=accelerator)
    finally:
        raw_model.use_graph_decoding = False

    evaluator.sync(accelerator)
    return evaluator.compute()


@gin.configurable
def train_rpg(
    # Model
    n_embd=448,
    n_layer=2,
    n_head=4,
    n_inner=1024,
    n_codebook=32,
    codebook_size=256,
    temperature=0.07,
    embd_pdrop=0.5,
    attn_pdrop=0.5,
    resid_pdrop=0.0,
    # Graph decoding
    num_beams=50,
    n_edges=50,
    propagation_steps=3,
    chunk_size=1024,
    # Training
    epochs=150,
    batch_size=256,
    learning_rate=3e-4,
    weight_decay=0.01,
    warmup_steps=10000,
    max_grad_norm=1.0,
    # Dataset
    max_seq_len=50,
    dataset_folder="dataset/amazon",
    split="beauty",
    encoder_model_name="sentence-transformers/sentence-t5-xl",
    sent_emb_pca=0,
    # Evaluation
    do_eval=True,
    eval_every_epoch=1,
    eval_batch_size=256,
    eval_with_graph=False,
    patience=20,
    # Checkpoint
    save_dir_root="out/rpg/amazon/{split}",
    save_every_epoch=50,
    # Logging
    wandb_logging=False,
    wandb_project="rpg_training",
    wandb_run_name=None,
    wandb_log_interval=100,
    # Accelerator
    amp=True,
    mixed_precision_type="bf16",
    seed=42,
    num_workers=4,
):
    """Train RPG model via the unified TrainerEngine."""
    _run_config = dict(locals())
    save_dir_root = save_dir_root.replace("{split}", split)
    logger = setup_logger(save_dir_root, name="rpg")
    set_seed(seed)
    accelerator = setup_accelerator(amp=amp, mixed_precision_type=mixed_precision_type)
    device = accelerator.device

    if wandb_logging and accelerator.is_main_process:
        import wandb

        setup_wandb(
            project=wandb_project,
            run_name=wandb_run_name,
            config=_run_config,
            step_metrics={"train/*": "global_step", "eval/*": "epoch"},
        )

    ds_kwargs = dict(
        root=dataset_folder,
        split=split,
        max_seq_len=max_seq_len,
        n_codebook=n_codebook,
        codebook_size=codebook_size,
        encoder_model_name=encoder_model_name,
        sent_emb_pca=sent_emb_pca,
    )
    train_ds = AmazonRPGDataset(train_test_split="train", **ds_kwargs)
    _run_config["evaluation_protocol"] = train_ds.evaluation_protocol

    logger.info("Items: %d, training samples: %d", train_ds.num_items - 1, len(train_ds))

    collate_train = partial(rpg_train_collate_fn, max_seq_len=max_seq_len)
    collate_eval = partial(rpg_eval_collate_fn, max_seq_len=max_seq_len)

    train_dl = make_dataloader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, collate_fn=collate_train,
    )
    eval_loaders = SequenceEvalLoaders(
        train_ds, AmazonRPGDataset, ds_kwargs, collate_eval, eval_batch_size, num_workers, accelerator,
    )

    item_id2tokens = train_ds.item_id2tokens.to(device)
    model = RPGModel(
        n_items=train_ds.num_items,
        n_codebook=n_codebook,
        codebook_size=codebook_size,
        item_id2tokens=item_id2tokens,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        n_inner=n_inner,
        max_seq_len=max_seq_len,
        temperature=temperature,
        embd_pdrop=embd_pdrop,
        attn_pdrop=attn_pdrop,
        resid_pdrop=resid_pdrop,
        num_beams=num_beams,
        n_edges=n_edges,
        propagation_steps=propagation_steps,
        chunk_size=chunk_size,
    )

    if accelerator.is_main_process:
        logger.info(model.n_parameters_str)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    train_dl = accelerator.prepare(train_dl)
    valid_dl = eval_loaders.valid() if do_eval else None
    total_steps = len(train_dl) * epochs
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)

    log_training_info(logger, model, train_dl, valid_dl, device=device)

    out_dir = Path(save_dir_root)
    best_path = out_dir / "best_model.pt"

    def save_ckpt(tag, epoch, mdl, meta):
        if not accelerator.is_main_process:
            return None
        target = best_path if tag == "best" else out_dir / f"checkpoint_{tag}.pt"
        atomic_torch_save(accelerator.unwrap_model(mdl).state_dict(), target)
        logger.info("Saved %s checkpoint to %s", tag, target)
        return target

    def load_best(mdl):
        if not best_path.is_file():
            raise FileNotFoundError(f"selected RPG checkpoint not found: {best_path}")
        accelerator.unwrap_model(mdl).load_state_dict(
            torch.load(str(best_path), map_location=device, weights_only=True)
        )
        if accelerator.is_main_process:
            logger.info(f"Loaded validation-selected model from {best_path}")

    cfg = TrainConfig(
        model_name="rpg",
        split=get_run_split(default=split),
        evaluation_protocol=train_ds.evaluation_protocol,
        save_dir=save_dir_root,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm if max_grad_norm > 0 else None,
        do_eval=do_eval,
        eval_every_epoch=eval_every_epoch,
        save_every_epoch=save_every_epoch,
        patience=patience,
        monitor_metric="NDCG@10",
        monitor_mode="max",
        scheduler_step_on="step",
        amp=amp,
        mixed_precision=mixed_precision_type,
        seed=seed,
        log_interval=wandb_log_interval,
        wandb_logging=wandb_logging,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
    )
    engine = TrainerEngine(cfg, accelerator, logger)
    result = engine.fit(
        model=model,
        optimizer=optimizer,
        train_loader=train_dl,
        valid_loader=valid_dl,
        test_loader_factory=eval_loaders.test,
        train_step_fn=lambda m, data: m(data["input_ids"], data["attention_mask"], labels=data["labels"])["loss"],
        eval_fn=evaluate,
        scheduler=lr_scheduler,
        save_checkpoint_fn=save_ckpt,
        load_best_fn=load_best,
        run_config=_run_config,
        results_extra={"evaluation_level": "item"},
        save_results=not (eval_with_graph and do_eval),
    )

    if eval_with_graph and do_eval:
        graph_test_dl = eval_loaders.test(batch_size=32)
        graph_metrics = evaluate(model, graph_test_dl, accelerator, use_graph=True)
        if accelerator.is_main_process:
            logger.info(
                "Test Results (graph): "
                + ", ".join([f"{k}={v:.4f}" for k, v in graph_metrics.items()])
            )
            if wandb_logging:
                wandb.log({f"test_graph/{k}": v for k, v in graph_metrics.items()})
        engine.record_results(
            result.test_metrics,
            best_epoch=result.best_epoch,
            best_metric=result.best_valid_metric,
            best_valid=result.valid_metrics,
            best_step=result.best_step,
            saved_ckpt=result.best_checkpoint,
            elapsed=result.elapsed_seconds,
            results_extra={
                "evaluation_level": "item",
                "graph_metrics": dict(graph_metrics),
            },
            run_config=_run_config,
            save_results=True,
        )
        accelerator.wait_for_everyone()


if __name__ == "__main__":
    parse_config()
    train_rpg()
