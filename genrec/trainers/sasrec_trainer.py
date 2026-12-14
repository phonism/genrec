"""
SASRec Trainer - Self-Attentive Sequential Recommendation

Uses the unified :class:`TrainerEngine` and vectorized :class:`TopKEvaluator`.
"""
from functools import partial

import gin
import torch
from torch.optim import Adam

from genrec.core.engine import TrainConfig, TrainerEngine
from genrec.core.evaluation import evaluate_next_item
from genrec.data.amazon_sasrec import (
    AmazonSASRecDataset,
    sasrec_collate_fn,
    sasrec_eval_collate_fn,
)
from genrec.models.sasrec import SASRec
from genrec.modules.utils import get_run_split, parse_config, setup_logger
from genrec.trainers.loaders import SequenceEvalLoaders, make_dataloader
from genrec.trainers.trainer_utils import (
    log_training_info,
    set_seed,
    setup_accelerator,
    setup_wandb,
)


@torch.no_grad()
def evaluate(model, dataloader, accelerator, top_ks=(1, 5, 10)):
    """Evaluate SASRec with vectorized Recall@K and NDCG@K across all ranks."""
    return evaluate_next_item(model, dataloader, accelerator, top_ks)


@gin.configurable
def train(
    epochs=200, batch_size=128, learning_rate=1e-3, weight_decay=0.0,
    max_seq_len=50, embed_dim=64, num_heads=2, num_blocks=2, ffn_dim=256, dropout=0.2,
    loss_type="bce",
    dataset_folder="dataset/amazon", split="beauty",
    do_eval=True, eval_every_epoch=1, eval_batch_size=256,
    patience=50,
    save_dir_root="out/sasrec/amazon/beauty", save_every_epoch=50,
    wandb_logging=False, wandb_project="sasrec_training", wandb_log_interval=100,
    amp=True, mixed_precision_type="bf16",
    resume_from_checkpoint=None,
    seed=42,
    legacy_padding=False,
    num_workers=4,
):
    """Train SASRec model via the unified TrainerEngine."""
    _run_config = dict(locals())
    _run_config["sequence_supervision"] = "legacy_padding" if legacy_padding else "real_pairs_v1"
    logger = setup_logger(save_dir_root, name="sasrec")
    set_seed(seed)
    accelerator = setup_accelerator(amp=amp, mixed_precision_type=mixed_precision_type)

    if wandb_logging and accelerator.is_main_process:
        setup_wandb(
            project=wandb_project,
            config=_run_config,
            step_metrics={"train/*": "global_step", "eval/*": "epoch"},
        )

    ds_kwargs = dict(root=dataset_folder, split=split, max_seq_len=max_seq_len)
    train_ds = AmazonSASRecDataset(train_test_split="train", **ds_kwargs)
    _run_config["evaluation_protocol"] = train_ds.evaluation_protocol

    num_items = train_ds.num_items
    logger.info("Items: %d, training samples: %d", num_items, len(train_ds))

    collate_train = partial(
        sasrec_collate_fn, max_seq_len=max_seq_len, legacy_padding=legacy_padding,
        num_items=num_items if loss_type == "bce" else 0,
    )
    collate_eval = partial(sasrec_eval_collate_fn, max_seq_len=max_seq_len)

    train_dl = make_dataloader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, collate_fn=collate_train)
    eval_loaders = SequenceEvalLoaders(
        train_ds, AmazonSASRecDataset, ds_kwargs, collate_eval, eval_batch_size, num_workers, accelerator,
    )

    model = SASRec(
        num_items=num_items,
        max_seq_len=max_seq_len,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_blocks=num_blocks,
        ffn_dim=ffn_dim,
        dropout=dropout,
        loss_type=loss_type,
        legacy_padding=legacy_padding,
    )
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.98))
    train_dl = accelerator.prepare(train_dl)
    valid_dl = eval_loaders.valid() if do_eval else None
    model, optimizer = accelerator.prepare(model, optimizer)
    log_training_info(logger, model, train_dl, valid_dl, device=accelerator.device)

    cfg = TrainConfig(
        model_name="sasrec",
        training_variant=None if legacy_padding else _run_config["sequence_supervision"],
        loss_type=loss_type,
        split=get_run_split(default=split),
        evaluation_protocol=train_ds.evaluation_protocol,
        save_dir=save_dir_root,
        resume_from=resume_from_checkpoint,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        do_eval=do_eval,
        eval_every_epoch=eval_every_epoch,
        save_every_epoch=save_every_epoch,
        patience=patience,
        monitor_metric="Recall@10",
        monitor_mode="max",
        amp=amp,
        mixed_precision=mixed_precision_type,
        seed=seed,
        log_interval=wandb_log_interval,
        wandb_logging=wandb_logging,
        wandb_project=wandb_project,
    )
    engine = TrainerEngine(cfg, accelerator, logger)
    engine.fit(
        model=model,
        optimizer=optimizer,
        train_loader=train_dl,
        valid_loader=valid_dl,
        test_loader_factory=eval_loaders.test,
        train_step_fn=lambda m, batch: m(batch["input_ids"], batch["targets"], batch.get("negatives"))[1],
        eval_fn=evaluate,
        run_config=_run_config,
        results_extra={"evaluation_level": "item"},
    )


if __name__ == "__main__":
    parse_config()
    train()
