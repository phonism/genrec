"""
Trainer for the COBRA model.
COBRA: Sparse Meets Dense - Unified Generative Recommendations with Cascaded Sparse-Dense Representations.
Uses the unified :class:`TrainerEngine` and vectorized :class:`TopKEvaluator`.
"""
from collections import defaultdict
from functools import partial
from typing import Any, Dict, List, Optional

import gin
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_cosine_schedule_with_warmup

from genrec.core.engine import TopKEvaluator, TrainConfig, TrainerEngine, updates_per_epoch
from genrec.core.evaluation import local_eval_rows
from genrec.models.cobra import Cobra
from genrec.modules.metrics import TopKAccumulator
from genrec.modules.utils import get_run_split, parse_config, setup_logger
from genrec.trainers.loaders import SequenceEvalLoaders, make_dataloader
from genrec.trainers.trainer_utils import set_seed, setup_accelerator, setup_wandb


def cobra_collate_fn(
    batch: List[Dict[str, Any]],
    pad_id: int = 0,
    n_codebooks: int = 3,
    is_train: bool = True,
) -> Dict[str, torch.Tensor]:
    """Collate function for COBRA dataset."""
    max_text_len = batch[0]["encoder_input_ids"].shape[-1]
    B = len(batch)

    if is_train:
        max_items = max(len(x["input_ids"]) // n_codebooks + 1 for x in batch)
        input_ids = torch.full((B, max_items * n_codebooks), pad_id, dtype=torch.long)
        item_ids = torch.full((B, max_items), -1, dtype=torch.long)
        encoder_input_ids = torch.zeros((B, max_items, max_text_len), dtype=torch.long)
        target_sem_ids = torch.zeros((B, n_codebooks), dtype=torch.long)

        for i, sample in enumerate(batch):
            history_len = len(sample["input_ids"])
            n_history_items = history_len // n_codebooks
            full_sem_ids = sample["input_ids"] + sample["target_sem_ids"]
            input_ids[i, :len(full_sem_ids)] = torch.tensor(full_sem_ids)
            full_item_ids = sample["history_item_ids"] + [sample["target_item"]]
            item_ids[i, :len(full_item_ids)] = torch.tensor(full_item_ids)
            encoder_input_ids[i, :n_history_items] = sample["encoder_input_ids"]
            encoder_input_ids[i, n_history_items:n_history_items + 1] = sample["target_encoder_input_ids"]
            target_sem_ids[i] = torch.tensor(sample["target_sem_ids"])
    else:
        max_items = max(len(x["input_ids"]) // n_codebooks for x in batch)
        input_ids = torch.full((B, max_items * n_codebooks), pad_id, dtype=torch.long)
        item_ids = torch.full((B, max_items), -1, dtype=torch.long)
        encoder_input_ids = torch.zeros((B, max_items, max_text_len), dtype=torch.long)
        target_sem_ids = torch.zeros((B, n_codebooks), dtype=torch.long)

        for i, sample in enumerate(batch):
            seq_len = len(sample["input_ids"])
            n_items = seq_len // n_codebooks
            input_ids[i, :seq_len] = torch.tensor(sample["input_ids"])
            item_ids[i, :n_items] = torch.tensor(sample["history_item_ids"])
            encoder_input_ids[i, :n_items] = sample["encoder_input_ids"]
            target_sem_ids[i] = torch.tensor(sample["target_sem_ids"])

    target_item_ids = torch.tensor([s["target_item"] for s in batch], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "item_ids": item_ids,
        "encoder_input_ids": encoder_input_ids,
        "target_sem_ids": target_sem_ids,
        "target_item_ids": target_item_ids,
    }


@gin.configurable
def train(
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    dataset_folder: str = "dataset/amazon",
    save_dir_root: str = "out/cobra/amazon/beauty",
    dataset=None,
    split_batches: bool = True,
    amp: bool = False,
    wandb_logging: bool = False,
    wandb_project: str = "cobra_training",
    wandb_run_name: str = None,
    wandb_log_interval: int = 10,
    mixed_precision_type: str = "fp16",
    gradient_accumulate_every: int = 1,
    max_train_batches: Optional[int] = None,
    save_every_epoch: int = 10,
    eval_valid_every_epoch: int = 5,
    eval_test_every_epoch: int = 10,
    do_eval: bool = True,
    # Model architecture
    encoder_n_layers: int = 1,
    encoder_hidden_dim: int = 768,
    encoder_num_heads: int = 8,
    encoder_vocab_size: int = 32128,
    id_vocab_size: int = 256,
    n_codebooks: int = 3,
    d_model: int = 384,
    max_len: int = 1024,
    temperature: float = 0.2,
    queue_size: int = 1024,
    # Decoder params (aligned with TIGER)
    decoder_n_layers: int = 8,
    decoder_num_heads: int = 6,
    decoder_dropout: float = 0.1,
    # Encoder type: "light" (random init) or "pretrained" (sentence-t5)
    encoder_type: str = "light",
    encoder_pooling: str = "mean",
    dense_negative_scope: str = "cross_sequence",
    use_dense_memory_queue: bool = False,
    # Training
    num_warmup_steps: int = 500,
    max_seq_len: int = 20,
    pretrained_rqvae_path: str = "./out/rqvae/amazon/beauty/checkpoint.pt",
    encoder_model_name: str = "sentence-transformers/sentence-t5-xl",
    resume_from_checkpoint: str = None,
    # Loss weights
    sparse_loss_weight: float = 1.0,
    dense_loss_weight: float = 1.0,
    # BeamFusion inference
    eval_n_beam: int = 32,
    eval_tau: float = 1.0,
    eval_psi: float = 16.0,
    constrain_to_catalog: bool = False,
    use_dense: bool = True,
    seed: int = 42,
    num_workers: int = 4,
):
    """Trains a COBRA model via the unified TrainerEngine."""
    if max_train_batches is not None and max_train_batches <= 0:
        raise ValueError("max_train_batches must be positive when provided")

    _run_config = dict(locals())
    logger = setup_logger(save_dir_root, name="cobra")
    set_seed(seed)

    accelerator = setup_accelerator(
        split_batches=split_batches,
        step_scheduler_with_optimizer=False,
        gradient_accumulate_every=gradient_accumulate_every,
        amp=amp,
        mixed_precision_type=mixed_precision_type,
    )
    device = accelerator.device

    if wandb_logging and accelerator.is_main_process:
        import wandb

        setup_wandb(
            project=wandb_project,
            run_name=wandb_run_name,
            config=_run_config,
            step_metrics={"train/*": "global_step", "eval/*": "epoch"},
        )

    # Create datasets (do NOT pass the model's encoder here; dataset embeddings must match RQ-VAE)
    ds_kwargs = dict(
        root=dataset_folder,
        max_seq_len=max_seq_len,
        pretrained_rqvae_path=pretrained_rqvae_path,
    )
    train_dataset = dataset(train_test_split="train", **ds_kwargs)
    _run_config["evaluation_protocol"] = train_dataset.evaluation_protocol

    pad_id = id_vocab_size * n_codebooks
    train_collate_fn = partial(cobra_collate_fn, pad_id=pad_id, n_codebooks=n_codebooks, is_train=True)
    eval_collate_fn = partial(cobra_collate_fn, pad_id=pad_id, n_codebooks=n_codebooks, is_train=False)

    train_dataloader = make_dataloader(
        train_dataset, batch_size=batch_size, drop_last=True, shuffle=True,
        num_workers=num_workers, pin_memory=True, prefetch_factor=4 if num_workers else None, collate_fn=train_collate_fn,
    )
    eval_loaders = SequenceEvalLoaders(
        train_dataset, dataset, ds_kwargs, eval_collate_fn, batch_size, num_workers, accelerator,
    )
    train_dataloader = accelerator.prepare(train_dataloader)
    logger.info("Training batches: %d", len(train_dataloader))

    model = Cobra(
        encoder_n_layers=encoder_n_layers,
        encoder_hidden_dim=encoder_hidden_dim,
        encoder_num_heads=encoder_num_heads,
        encoder_vocab_size=encoder_vocab_size,
        id_vocab_size=id_vocab_size,
        n_codebooks=n_codebooks,
        d_model=d_model,
        max_len=max_len,
        temperature=temperature,
        queue_size=queue_size,
        decoder_n_layers=decoder_n_layers,
        decoder_num_heads=decoder_num_heads,
        decoder_dropout=decoder_dropout,
        encoder_type=encoder_type,
        encoder_model_name=encoder_model_name,
        encoder_pooling=encoder_pooling,
        dense_negative_scope=dense_negative_scope,
        use_dense_memory_queue=use_dense_memory_queue,
        use_dense=use_dense,
    )

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    train_batches_per_epoch = len(train_dataloader)
    if max_train_batches is not None:
        train_batches_per_epoch = min(train_batches_per_epoch, max_train_batches)
    total_steps = updates_per_epoch(train_batches_per_epoch, gradient_accumulate_every) * epochs
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps
    )
    model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)
    logger.info(f"Device: {device}, Num Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Prepare item catalog data for BeamFusion evaluation
    item_sem_ids = torch.tensor(train_dataset.sem_ids_list, dtype=torch.long, device=device)
    sem_id_to_items = defaultdict(list)
    for item_idx, sem_ids in enumerate(train_dataset.sem_ids_list):
        sem_id_to_items[tuple(sem_ids)].append(item_idx)
    sem_id_to_items = dict(sem_id_to_items)
    logger.info(
        "Prepared BeamFusion catalog: items=%d, unique_sids=%d",
        len(train_dataset.sem_ids_list), len(sem_id_to_items),
    )

    @torch.no_grad()
    def compute_item_dense_vecs(mdl, ds, enc_batch_size=64):
        """Compute normalized dense catalog vectors in eval mode without toggling back to train."""
        mdl.eval()
        raw_mdl = accelerator.unwrap_model(mdl)
        all_vecs = []
        n_items = len(ds.item_texts)
        for start_idx in range(0, n_items, enc_batch_size):
            end_idx = min(start_idx + enc_batch_size, n_items)
            texts = [ds.item_texts.get(i, f"item_{i}") for i in range(start_idx, end_idx)]
            encoded = ds.tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=ds.max_text_len,
                return_tensors="pt",
            )
            encoder_input_ids = encoded["input_ids"].to(device).unsqueeze(1)
            vecs = raw_mdl.encoder(encoder_input_ids).squeeze(1)
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=-1)
            all_vecs.append(vecs.cpu())
        return torch.cat(all_vecs, dim=0).to(device)

    diag_state: Dict[str, Any] = {
        "last_sparse_metrics": {},
        "last_sid_metrics": {},
        "epoch_acc_correct": 0.0,
        "epoch_acc_total": 0.0,
        "epoch_recall_correct": 0.0,
        "epoch_recall_total": 0.0,
        "last_output": None,
    }

    @torch.no_grad()
    def evaluate_split(mdl, dataloader, acc):
        mdl.eval()
        raw_mdl = acc.unwrap_model(mdl)
        item_dense_vecs = compute_item_dense_vecs(mdl, train_dataset, enc_batch_size=64)
        item_eval = TopKEvaluator(ks=(1, 5, 10))
        sid_accumulator = TopKAccumulator()
        sparse_accumulator = TopKAccumulator()
        codebook_correct = [0] * n_codebooks
        codebook_total = 0

        for data in tqdm(dataloader, "Evaluating COBRA", disable=not acc.is_main_process):
            generated = raw_mdl.beam_fusion(
                input_ids=data["input_ids"].to(device),
                encoder_input_ids=data["encoder_input_ids"].to(device),
                item_dense_vecs=item_dense_vecs,
                item_sem_ids=item_sem_ids,
                sem_id_to_items=sem_id_to_items,
                n_candidates=10,
                n_beam=eval_n_beam,
                tau=eval_tau,
                psi=eval_psi,
                constrain_to_catalog=constrain_to_catalog,
            )
            count = local_eval_rows(acc, len(data["target_item_ids"]))
            target_item = data["target_item_ids"][:count].to(device)
            target_sid = data["target_sem_ids"][:count].to(device)
            item_eval.update(target_item, generated.item_ids[:count])
            sid_accumulator.accumulate(actual=target_sid, top_k=generated.sem_ids[:count])

            sparse_gen = raw_mdl.generate(
                input_ids=data["input_ids"].to(device),
                encoder_input_ids=data["encoder_input_ids"].to(device),
                n_candidates=10,
            )
            sparse_accumulator.accumulate(actual=target_sid, top_k=sparse_gen.sem_ids[:count])

            top1 = generated.sem_ids[:count, 0, :]
            for c in range(n_codebooks):
                codebook_correct[c] += (top1[:, c] == target_sid[:, c]).sum().item()
            codebook_total += target_sid.size(0)

        item_eval.sync(acc)
        sid_accumulator.sync_across_processes(acc)
        sparse_accumulator.sync_across_processes(acc)
        counts = torch.tensor(codebook_correct + [codebook_total], device=device, dtype=torch.float64)
        counts = acc.reduce(counts, reduction="sum")
        total = max(int(counts[-1].item()), 1)
        c_accs = [float(v) / total for v in counts[:-1]]

        item_metrics = item_eval.compute()
        sid_metrics = sid_accumulator.reduce()
        sparse_metrics = sparse_accumulator.reduce()
        diag_state["last_sid_metrics"] = sid_metrics
        diag_state["last_sparse_metrics"] = sparse_metrics

        if acc.is_main_process:
            logger.info("BeamFusion ITEM-level: %s", item_metrics)
            logger.info("BeamFusion sem-id diagnostic (not directly comparable): %s", sid_metrics)
            logger.info("Sparse-only sem-id: %s", sparse_metrics)
            logger.info("Per-codebook acc: " + ", ".join(f"c{c}={c_accs[c]:.4f}" for c in range(n_codebooks)))
        return item_metrics

    def train_step(mdl, data):
        with accelerator.autocast():
            output = mdl(
                input_ids=data["input_ids"].to(device),
                encoder_input_ids=data["encoder_input_ids"].to(device),
                item_ids=data["item_ids"].to(device),
            )
            loss = sparse_loss_weight * output.loss_sparse + dense_loss_weight * output.loss_dense
        diag_state["epoch_acc_correct"] += output.acc_correct.item()
        diag_state["epoch_acc_total"] += output.acc_total.item()
        diag_state["epoch_recall_correct"] += output.recall_correct.item()
        diag_state["epoch_recall_total"] += output.recall_total.item()
        diag_state["last_output"] = output
        return loss

    def on_step_end(epoch, global_step, loss_val):
        output = diag_state["last_output"]
        if output is None:
            return
        if wandb_logging and accelerator.is_main_process and global_step % wandb_log_interval == 0:
            epoch_acc = diag_state["epoch_acc_correct"] / max(diag_state["epoch_acc_total"], 1)
            epoch_recall = diag_state["epoch_recall_correct"] / max(diag_state["epoch_recall_total"], 1)
            wandb.log({
                "global_step": global_step,
                "train/loss_sparse": output.loss_sparse.item(),
                "train/loss_dense": output.loss_dense.item(),
                "train/acc": epoch_acc,
                "train/recall": epoch_recall,
                "train/vec_cos_sim": output.vec_cos_sim.item(),
                "train/codebook_entropy": output.codebook_entropy.item(),
            })

    def on_epoch_end(epoch, row):
        epoch_acc = diag_state["epoch_acc_correct"] / max(diag_state["epoch_acc_total"], 1)
        epoch_recall = diag_state["epoch_recall_correct"] / max(diag_state["epoch_recall_total"], 1)
        if accelerator.is_main_process:
            logger.info("Epoch %d - acc: %.4f, recall: %.4f", epoch, epoch_acc, epoch_recall)
            if wandb_logging:
                wandb.log({"epoch": epoch, "train/epoch_acc": epoch_acc, "train/epoch_recall": epoch_recall})
        diag_state["epoch_acc_correct"] = 0.0
        diag_state["epoch_acc_total"] = 0.0
        diag_state["epoch_recall_correct"] = 0.0
        diag_state["epoch_recall_total"] = 0.0

    cfg = TrainConfig(
        model_name="cobra",
        split=get_run_split(),
        evaluation_protocol=train_dataset.evaluation_protocol,
        save_dir=save_dir_root,
        resume_from=resume_from_checkpoint,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        gradient_accumulation_steps=gradient_accumulate_every,
        max_grad_norm=1.0,
        do_eval=do_eval,
        eval_every_epoch=eval_valid_every_epoch,
        save_every_epoch=save_every_epoch,
        save_final=True,
        patience=0,
        monitor_metric="Recall@10",
        monitor_mode="max",
        scheduler_step_on="step",
        max_train_batches=max_train_batches,
        amp=amp,
        mixed_precision=mixed_precision_type,
        seed=seed,
        log_interval=wandb_log_interval,
        wandb_logging=wandb_logging,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
    )
    engine = TrainerEngine(cfg, accelerator, logger, best_filename="best_model.pt")
    engine.fit(
        model=model,
        optimizer=optimizer,
        train_loader=train_dataloader,
        valid_loader=eval_loaders.valid() if do_eval else None,
        test_loader_factory=eval_loaders.test,
        train_step_fn=train_step,
        eval_fn=evaluate_split if do_eval else None,
        scheduler=lr_scheduler,
        on_step_end=on_step_end,
        on_epoch_end=on_epoch_end,
        run_config=_run_config,
        results_extra_fn=lambda: {
            "evaluation_level": "item",
            "test_policy": "one_shot_after_validation_selection",
            "sid_reference_note": "logged only; not used for selection or headline",
            "sparse_only_metrics": dict(diag_state["last_sparse_metrics"]),
            "beam_fusion": {
                "n_beam": eval_n_beam,
                "tau": eval_tau,
                "psi": eval_psi,
                "constrain_to_catalog": constrain_to_catalog,
            },
        },
        save_results=do_eval,
    )
    accelerator.end_training()


if __name__ == "__main__":
    parse_config()
    train()
