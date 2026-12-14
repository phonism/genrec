"""GenRec CTR training/evaluation via the unified TrainerEngine & BinaryCTREvaluator.

Supports RankMixer, RankElastor, TokenMixer-Large, and Wukong over frozen
Criteo_x1 Parquet files or streaming Parquet datasets.
"""
from __future__ import annotations

import json
from pathlib import Path

import gin
import torch
from accelerate.utils import send_to_device

from genrec.core.engine import BinaryCTREvaluator, TrainConfig, TrainerEngine
from genrec.core.model import parameter_summary
from genrec.data.criteo_ranking import ranking_dataset
from genrec.models.rankmixer import RankElastor, RankMixer
from genrec.models.tokenmixer_large import PAPER, SparsePerTokenMoE, TokenMixerLarge
from genrec.models.wukong import Wukong
from genrec.modules.utils import parse_config, setup_logger
from genrec.trainers.loaders import make_dataloader
from genrec.trainers.trainer_utils import file_sha256, save_run_results, set_seed, setup_accelerator


def streaming_loss(model, batch, accelerator):
    """Weight local means so DDP averages over real rows, including an uneven tail."""
    features, labels = batch["features"], batch["labels"]
    scale = 1.0
    if "valid_rows" in batch:
        # The stream appends at most one padding row. A rank with no real rows
        # still runs forward/backward with zero weight to participate in DDP.
        count = int(batch["valid_rows"].sum())
        if 0 < count < len(labels):
            features = {name: value[:count] for name, value in features.items()}
            labels = labels[:count]
        scale = count * accelerator.num_processes / batch["global_rows"]
    features, labels = send_to_device((features, labels), accelerator.device)
    loss = model(features, labels)[1]
    return loss if scale == 1.0 else loss * scale


@torch.no_grad()
def evaluate(model, loader, accelerator):
    """Evaluate binary CTR model with distributed-safe AUC and LogLoss."""
    model.eval()
    evaluator = BinaryCTREvaluator()
    for batch in loader:
        batch = send_to_device(batch, accelerator.device)
        logits, _ = model(batch["features"])
        evaluator.update(batch["labels"], logits, accelerator=accelerator, valid_rows=batch.get("valid_rows"))
    return evaluator.compute()


@gin.configurable
def train(model_name="rankmixer", dataset_folder="dataset/criteo_x1/criteo_x1_7b681156",
          save_dir_root="out/framework/rankmixer/criteo_x1/seed{seed}", seed=42,
          epochs=100, batch_size=4096, eval_batch_size=4096, learning_rate=1e-3,
          embedding_dim=20, token_num=15, token_dim=30, num_blocks=2,
          ffn_hidden=30, tokenizer_hidden=500, tokenizer_dropout=0.1,
          expansion_rate=3, embedding_regularizer=1e-5, patience=2,
          min_delta=1e-6, reduce_lr_on_plateau=True, max_gradient_norm=10.0,
          num_workers=3, max_train_rows=None, max_eval_rows=None,
          amp=False, mixed_precision_type="bf16", log_interval=100,
          optimizer_name="adam", embedding_learning_rate=None, tokenmixer_params=None,
          wukong_params=None, resume_from_checkpoint=None, streaming=False):
    run_config = dict(locals())
    run_config["evaluation_protocol"] = "criteo_x1_validation_logloss"
    if model_name not in {"rankmixer", "rankelastor", "tokenmixer_large", "wukong"}:
        raise ValueError("unknown ranking model")
    if optimizer_name not in {"adam", "adagrad"}:
        raise ValueError("optimizer_name must be adam or adagrad")
    if min(epochs, batch_size, eval_batch_size, patience, log_interval) < 1:
        raise ValueError("epochs, batch sizes and patience must be positive")

    output = Path(save_dir_root.format(seed=seed))
    output.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(str(output), name=model_name)
    set_seed(seed)
    accelerator = setup_accelerator(amp=amp, mixed_precision_type=mixed_precision_type)

    def build_loader(phase):
        training = phase == "train"
        size = batch_size if training else eval_batch_size
        ds = ranking_dataset(
            dataset_folder, phase, streaming=streaming, batch_size=size,
            max_rows=max_train_rows if training else max_eval_rows,
            rank=accelerator.process_index, world_size=accelerator.num_processes,
        )
        run_config[f"{phase}_samples"] = ds.num_rows
        loader = make_dataloader(
            ds, batch_size=None if streaming else size, shuffle=training and not streaming,
            num_workers=num_workers, pin_memory=training and torch.cuda.is_available(),
        )
        # Streaming already partitions complete batches across ranks and workers.
        return loader if streaming else accelerator.prepare(loader)

    train_dl, valid_dl = build_loader("train"), build_loader("valid")
    train_ds = train_dl.dataset
    if streaming:
        run_config["training_order"] = "streaming_parquet"

    kwargs = dict(feature_map=train_ds.feature_map, embedding_dim=embedding_dim,
                  token_num=token_num, token_dim=token_dim, num_blocks=num_blocks,
                  tokenizer_hidden=tokenizer_hidden,
                  tokenizer_dropout=tokenizer_dropout, embedding_regularizer=embedding_regularizer)
    model_cls = {
        "rankmixer": RankMixer,
        "rankelastor": RankElastor,
        "tokenmixer_large": TokenMixerLarge,
        "wukong": Wukong,
    }[model_name]
    if model_name == "wukong":
        kwargs = dict(feature_map=train_ds.feature_map, embedding_dim=embedding_dim,
                      num_blocks=num_blocks, embedding_regularizer=embedding_regularizer)
        kwargs.update(wukong_params or {})
    elif model_name == "tokenmixer_large":
        kwargs.update(tokenmixer_params or {})
    else:
        kwargs["ffn_hidden"] = ffn_hidden
    if model_name == "rankelastor":
        kwargs["expansion_rate"] = expansion_rate

    model = model_cls(**kwargs)
    implementation = type(model).__module__
    run_config["implementation"] = implementation
    model_info = parameter_summary(model)
    inactive_expert_parameters = sum(
        m.slots * (m.num_experts - m.top_k) * 3 * m.width * m.hidden
        for m in model.modules() if isinstance(m, SparsePerTokenMoE)
    )
    model_info["parameters_active_non_embedding_per_example_training"] = (
        model_info["parameters_non_embedding"] - inactive_expert_parameters
    )

    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    else:
        sparse_parameters = [m.weight for m in model.modules() if isinstance(m, torch.nn.Embedding)]
        sparse_ids = {id(p) for p in sparse_parameters}
        dense_parameters = [p for p in model.parameters() if id(p) not in sparse_ids]
        optimizer = torch.optim.Adagrad([
            {"params": dense_parameters, "lr": learning_rate},
            {"params": sparse_parameters, "lr": embedding_learning_rate or learning_rate},
        ])

    model, optimizer = accelerator.prepare(model, optimizer)
    logger.info("GenRec %s: %s; %s train samples", model_name, model_info, train_ds.num_rows)
    if accelerator.is_main_process:
        (output / "operative.gin").write_text(gin.operative_config_str())
        (output / "resolved-config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def on_plateau(opt, _wait):
        if reduce_lr_on_plateau:
            for group in opt.param_groups:
                group["lr"] = max(group["lr"] * 0.1, 1e-6)

    def on_epoch_end(_epoch, _row):
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            if hasattr(unwrapped, "routing_summary"):
                (output / "routing-stats.json").write_text(
                    json.dumps(unwrapped.routing_summary(), indent=2) + "\n"
                )

    def train_step(mdl, batch):
        if streaming:
            return streaming_loss(mdl, batch, accelerator)
        return mdl(batch["features"], batch["labels"])[1]

    cfg = TrainConfig(
        model_name=model_name,
        training_variant=run_config.get("training_order"),
        split="criteo_x1",
        evaluation_protocol="criteo_x1_validation_logloss",
        save_dir=str(output),
        resume_from=resume_from_checkpoint,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        max_grad_norm=max_gradient_norm,
        do_eval=True,
        eval_every_epoch=1,
        patience=patience,
        min_delta=min_delta,
        monitor_metric="logloss",
        monitor_mode="min",
        amp=amp,
        mixed_precision=mixed_precision_type,
        seed=seed,
        log_interval=log_interval,
    )

    engine = TrainerEngine(cfg, accelerator, logger)
    result = engine.fit(
        model=model,
        optimizer=optimizer,
        train_loader=train_dl,
        valid_loader=valid_dl,
        test_loader_factory=lambda: build_loader("test"),
        train_step_fn=train_step,
        eval_fn=evaluate,
        on_plateau=on_plateau,
        on_epoch_end=on_epoch_end,
        checkpoint_extra={"model_name": model_name, "model_config": kwargs},
        run_config=run_config,
        save_results=False,
    )
    if result.best_epoch < 0:
        raise RuntimeError("no validation-selected checkpoint was saved")

    if accelerator.is_main_process and result.test_metrics is not None:
        root = Path(dataset_folder)
        input_files = [root / "feature_map.json", *(root / f"{phase}.parquet" for phase in ("train", "valid", "test"))]
        extra = {
            "evaluation_level": "exposure",
            "task": "binary_CTR",
            "model_info": model_info,
            "implementation": implementation,
            "trainer": __name__,
            "upstream_network_imported": False,
            "best_epoch": result.best_epoch,
            "best_step": result.best_step,
            "best_valid_logloss": result.best_valid_metric,
            "data_sha256": {str(p): file_sha256(p) for p in input_files},
            "checkpoint_sha256": file_sha256(str(result.best_checkpoint)),
            "elapsed_seconds": result.elapsed_seconds,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "smoke": max_train_rows is not None or max_eval_rows is not None,
            "paper_scope": (
                "independent_paper_public_CTR_adaptation"
                if model_name in {"tokenmixer_large", "wukong"}
                else "public_CTR_configuration_adaptation"
            ),
            "code_origin": (
                "paper_based_backbone_with_framework_feature_adapter"
                if model_name in {"tokenmixer_large", "wukong"}
                else "MIT_public_source_port"
            ),
            "paper_reference": (
                ("https://arxiv.org/abs/2403.02545v4" if model_name == "wukong" else PAPER)
                if model_name in {"tokenmixer_large", "wukong"}
                else None
            ),
            "upstream_reference": (
                None
                if model_name in {"tokenmixer_large", "wukong"}
                else "vasile-paskardlgm/RankElastor@68e5f29c9147b0c2263a1d28216b500940c057fe"
            ),
            "optimizer": optimizer_name,
        }
        save_run_results(str(output), model_name, "criteo_x1", seed, result.test_metrics, run_config, extra)


if __name__ == "__main__":
    parse_config()
    train()
