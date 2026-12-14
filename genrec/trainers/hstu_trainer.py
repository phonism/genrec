"""
HSTU Trainer - Hierarchical Sequential Transduction Unit

Uses the unified :class:`TrainerEngine` and vectorized :class:`TopKEvaluator`.
"""
from functools import partial

import gin
import torch
from torch.optim import Adam

from genrec.core.engine import TrainConfig, TrainerEngine
from genrec.core.evaluation import evaluate_next_item
from genrec.data.amazon_hstu import (
    AmazonHSTUDataset,
    hstu_collate_fn,
    hstu_eval_collate_fn,
)
from genrec.data.ml1m_hstu import MovieLens1MHSTUDataset
from genrec.models.hstu import HSTU
from genrec.modules.utils import get_run_split, parse_config, setup_logger
from genrec.trainers.loaders import SequenceEvalLoaders, make_dataloader
from genrec.trainers.trainer_utils import (
    set_seed,
    setup_accelerator,
    setup_wandb,
)


@torch.no_grad()
def evaluate(model, dataloader, accelerator, use_temporal_bias=True, top_ks=(1, 5, 10)):
    """Evaluate HSTU with vectorized Recall@K and NDCG@K across all ranks."""
    return evaluate_next_item(model, dataloader, accelerator, top_ks, use_timestamps=use_temporal_bias)


@gin.configurable
def train(
    epochs=200, batch_size=128, learning_rate=1e-3, weight_decay=0.0,
    max_seq_len=50, embed_dim=64, num_heads=2, num_blocks=2, dropout=0.2,
    dqk=None, dv=None,
    use_position_bias=True, concat_ua=False,
    num_position_buckets=32, num_time_buckets=64, use_temporal_bias=True,
    loss_type="ce", num_negatives=128, ss_temperature=0.05, ss_l2_norm=True,
    ss_sampling_strategy="local",
    dataset_folder="dataset/amazon", split="beauty",
    dataset_type="amazon",
    do_eval=True, eval_every_epoch=10, eval_batch_size=256,
    patience=50,
    save_dir_root="out/hstu/amazon/beauty", save_every_epoch=50,
    wandb_logging=False, wandb_project="hstu_training", wandb_log_interval=100,
    amp=True, mixed_precision_type="bf16",
    resume_from_checkpoint=None,
    seed=42,
    legacy_padding=False,
    num_workers=4,
):
    """Train HSTU model via the unified TrainerEngine."""
    valid_loss_types = {"ce", "sampled_softmax"}
    if loss_type not in valid_loss_types:
        raise ValueError(
            f"loss_type must be one of {sorted(valid_loss_types)}, got {loss_type!r}"
        )
    valid_sampling_strategies = {"local", "in_batch", "global"}
    if loss_type == "sampled_softmax" and ss_sampling_strategy not in valid_sampling_strategies:
        raise ValueError(
            "ss_sampling_strategy must be one of "
            f"{sorted(valid_sampling_strategies)}, got {ss_sampling_strategy!r}"
        )

    _run_config = dict(locals())
    _run_config["sequence_supervision"] = "legacy_padding" if legacy_padding else "real_pairs_v1"
    logger = setup_logger(save_dir_root, name="hstu")
    set_seed(seed)
    accelerator = setup_accelerator(amp=amp, mixed_precision_type=mixed_precision_type)

    if wandb_logging and accelerator.is_main_process:
        setup_wandb(
            project=wandb_project,
            config=_run_config,
            step_metrics={"train/*": "global_step", "eval/*": "epoch"},
        )

    if dataset_type == "ml1m":
        DatasetCls = MovieLens1MHSTUDataset
    elif dataset_type == "amazon":
        DatasetCls = AmazonHSTUDataset
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")

    ds_kwargs = dict(root=dataset_folder, split=split, max_seq_len=max_seq_len)
    train_ds = DatasetCls(train_test_split="train", **ds_kwargs)
    protocol = getattr(train_ds, "evaluation_protocol", "leave_one_out")
    _run_config["evaluation_protocol"] = protocol

    num_items = train_ds.num_items
    logger.info("Items: %d, training samples: %d", num_items, len(train_ds))

    collate_train = partial(
        hstu_collate_fn, max_seq_len=max_seq_len, legacy_padding=legacy_padding,
    )
    collate_eval = partial(hstu_eval_collate_fn, max_seq_len=max_seq_len)

    train_dl = make_dataloader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, collate_fn=collate_train)
    eval_loaders = SequenceEvalLoaders(
        train_ds, DatasetCls, ds_kwargs, collate_eval, eval_batch_size, num_workers, accelerator,
    )

    is_ss = loss_type == "sampled_softmax"
    model = HSTU(
        num_items=num_items,
        max_seq_len=max_seq_len,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_blocks=num_blocks,
        dropout=dropout,
        num_position_buckets=num_position_buckets,
        num_time_buckets=num_time_buckets,
        use_temporal_bias=use_temporal_bias,
        score_l2_norm=(is_ss and ss_l2_norm),
        score_temperature=(ss_temperature if is_ss else 1.0),
        dqk=dqk,
        dv=dv,
        use_position_bias=use_position_bias,
        concat_ua=concat_ua,
    )
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.98))
    train_dl = accelerator.prepare(train_dl)
    valid_dl = eval_loaders.valid() if do_eval else None
    model, optimizer = accelerator.prepare(model, optimizer)

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model params: {num_params:,}, Temporal bias: {use_temporal_bias}, Loss: {loss_type}")

    def train_step(prepared_model, batch):
        timestamps = batch["timestamps"] if use_temporal_bias else None
        if is_ss:
            _, loss = prepared_model(
                batch["input_ids"], timestamps, batch["targets"],
                sampled_softmax=True, num_negatives=num_negatives,
                sampling_strategy=ss_sampling_strategy,
            )
            return loss
        _, loss = prepared_model(batch["input_ids"], timestamps, batch["targets"])
        return loss

    cfg = TrainConfig(
        model_name="hstu",
        training_variant=None if legacy_padding else _run_config["sequence_supervision"],
        loss_type=loss_type,
        split=get_run_split(default=split),
        evaluation_protocol=protocol,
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
        train_step_fn=train_step,
        eval_fn=lambda m, dl, acc: evaluate(m, dl, acc, use_temporal_bias=use_temporal_bias),
        run_config=_run_config,
        results_extra={"loss_type": loss_type, "evaluation_level": "item"},
    )


if __name__ == "__main__":
    parse_config()
    train()
