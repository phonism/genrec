"""FuXi-alpha / beta / gamma training in GenRec via the unified TrainerEngine.

The ``native_fixed_final_epoch`` protocol deliberately has no validation-based
selection; its input CSV and catalogue match the original public ML-1M run.
The optional ``leave_one_out`` protocol has a separate validation split/selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import gin
import torch
from torch.utils.data import DataLoader

from genrec.core.engine import TopKEvaluator, TrainConfig, TrainerEngine
from genrec.data.sequential_csv import SequentialCSVDataset
from genrec.models.fuxi_alpha import FuXiAlpha
from genrec.models.fuxi_beta import FuXiBeta
from genrec.models.fuxi_gamma import FuXiGamma
from genrec.modules.utils import parse_config, setup_logger
from genrec.trainers.trainer_utils import file_sha256, set_seed, setup_accelerator


@torch.no_grad()
def evaluate(model, loader, accelerator, candidate_ids, top_ks=(1, 10, 50)):
    """Evaluate FuXi models with full-catalogue history filtering and MRR@2500."""
    model.eval()
    candidates = candidate_ids.to(accelerator.device)
    maxk = min(max(2500, max(top_ks)), len(candidates))
    evaluator = TopKEvaluator(ks=top_ks, compute_mrr=True, mrr_cutoff=2500)

    for batch in loader:
        logits, _ = model(batch["input_ids"], batch["timestamps"], last_only=True)
        scores = logits.index_select(-1, candidates)
        seen = batch["input_ids"]
        mask = torch.zeros(len(logits), logits.shape[-1], dtype=torch.bool, device=logits.device)
        mask.scatter_(1, seen, True)
        scores = scores.masked_fill(mask.index_select(-1, candidates), float("-inf"))
        top = scores.topk(maxk, dim=-1)
        ranked = candidates[top.indices].masked_fill(torch.isneginf(top.values), 0)
        ranked, targets = accelerator.gather_for_metrics((ranked, batch["target_items"]))
        evaluator.update(targets, ranked)

    if evaluator.total == 0:
        raise ValueError("empty sequence evaluation loader")
    return evaluator.compute()


@gin.configurable
def train(dataset_path="dataset/ml-1m/sasrec_format.csv", catalog_path=None,
          save_dir_root="out/framework/fuxi_alpha/ml1m/seed{seed}", seed=42,
          evaluation_protocol="native_fixed_final_epoch", epochs=101,
          batch_size=128, eval_batch_size=128, learning_rate=1e-3, weight_decay=0.0,
          max_seq_len=200, max_output_len=11, embed_dim=50, num_blocks=2,
          num_heads=1, dqk=50, dv=50, dropout=0.2, ffn_multiply=1,
          ffn_single_stage=False, num_negatives=128, temperature=0.05,
          patience=10, num_workers=4, max_rows=None, amp=False,
          mixed_precision_type="bf16", enable_tf32=True, interaction_bf16=True,
          log_interval=100, model_name="fuxi_alpha", resume_from_checkpoint=None):
    config = dict(locals())
    classes = {"fuxi_alpha": FuXiAlpha, "fuxi_beta": FuXiBeta, "fuxi_gamma": FuXiGamma}
    references = {
        "fuxi_alpha": "USTC-StarTeam/FuXi-alpha@69b46a9ddff8f6fa40c057a02b9f86e7bf38983e",
        "fuxi_beta": "USTC-StarTeam/FuXi-beta@4fc73bc6b3a4d66d6a37e4178d567ca83edb7a73",
        "fuxi_gamma": "Yeedzhi/FuXi-gamma@b434e5daab49cc973740af7b4d219f7133b9d84b",
    }
    if model_name not in classes:
        raise ValueError("unknown FuXi model")
    implementation = classes[model_name].__module__
    config["implementation"] = implementation
    if min(epochs, batch_size, eval_batch_size, num_negatives, log_interval) < 1:
        raise ValueError("training counts must be positive")
    if evaluation_protocol == "native_fixed_final_epoch" and catalog_path is None:
        raise ValueError("the native ML-1M comparison requires its processed item catalogue CSV")

    output = Path(save_dir_root.format(seed=seed))
    output.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(str(output), name=model_name)
    set_seed(seed)
    accelerator = setup_accelerator(amp=amp, mixed_precision_type=mixed_precision_type)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = enable_tf32
        torch.backends.cudnn.allow_tf32 = enable_tf32
        torch.cuda.reset_peak_memory_stats()

    ds_args = dict(path=dataset_path, max_seq_len=max_seq_len, max_output_len=max_output_len,
                   evaluation_protocol=evaluation_protocol, max_rows=max_rows, catalog_path=catalog_path)
    train_ds = SequentialCSVDataset(phase="train", **ds_args)
    test_ds = SequentialCSVDataset(phase="test", **ds_args)
    config["train_samples"] = len(train_ds)
    config["test_samples"] = len(test_ds)

    kwargs = dict(num_items=train_ds.num_items, max_seq_len=max_seq_len,
                  max_output_len=max_output_len, embed_dim=embed_dim, num_blocks=num_blocks,
                  num_heads=num_heads, dqk=dqk, dv=dv, dropout=dropout,
                  ffn_multiply=ffn_multiply, ffn_single_stage=ffn_single_stage,
                  temperature=temperature, candidate_ids=train_ds.candidate_ids,
                  interaction_bf16=interaction_bf16)
    model = classes[model_name](**kwargs)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  betas=(0.9, 0.98), weight_decay=weight_decay)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    model, optimizer, train_dl = accelerator.prepare(model, optimizer, train_dl)
    valid_dl = None
    if evaluation_protocol == "leave_one_out":
        valid_ds = SequentialCSVDataset(phase="valid", **ds_args)
        valid_dl = accelerator.prepare(DataLoader(valid_ds, batch_size=eval_batch_size,
                                                  shuffle=False, num_workers=num_workers))

    if accelerator.is_main_process:
        (output / "operative.gin").write_text(gin.operative_config_str())
        (output / "resolved-config.json").write_text(json.dumps(config, indent=2) + "\n")
    logger.info("GenRec %s: %s parameters, %s users, protocol=%s", model_name, params, len(train_ds), evaluation_protocol)

    cfg = TrainConfig(
        model_name=model_name,
        split="ml1m",
        evaluation_protocol=evaluation_protocol,
        save_dir=str(output),
        resume_from=resume_from_checkpoint,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        do_eval=(valid_dl is not None),
        eval_every_epoch=1,
        patience=patience,
        monitor_metric="Recall@10",
        monitor_mode="final" if valid_dl is None else "max",
        amp=amp,
        mixed_precision=mixed_precision_type,
        seed=seed,
        log_interval=log_interval,
    )
    files = [dataset_path] + ([catalog_path] if catalog_path else [])
    extra = {
        "evaluation_level": "item",
        "implementation": implementation,
        "upstream_network_imported": False,
        "selection": "fixed_final_epoch" if valid_dl is None else "validation_recall_at_10",
        "parameters_total": params,
        "data_sha256": {str(p): file_sha256(p) for p in files},
        "smoke": max_rows is not None,
        "protocol_note": "source CSV/catalogue and target timestamps; separate from Amazon matrix",
        "mrr_definition": "public evaluator: top-2500 rank, absent target assigned rank 2501",
        "upstream_reference": references[model_name],
        "mechanism_scope": (
            "released dense causal base; diagonal-sparse kernels not claimed"
            if model_name == "fuxi_gamma"
            else "published default base"
        ),
    }

    engine = TrainerEngine(cfg, accelerator, logger)
    engine.fit(
        model=model,
        optimizer=optimizer,
        train_loader=train_dl,
        valid_loader=valid_dl,
        test_loader_factory=lambda: accelerator.prepare(
            DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers)
        ),
        train_step_fn=lambda m, b: m(b["input_ids"], b["timestamps"], b["targets"], num_negatives=num_negatives)[1],
        eval_fn=lambda m, dl, acc: evaluate(m, dl, acc, acc.unwrap_model(m).candidate_ids),
        checkpoint_extra={"model_name": model_name, "model_config": kwargs},
        run_config=config,
        results_extra=extra,
    )


if __name__ == "__main__":
    parse_config()
    train()
