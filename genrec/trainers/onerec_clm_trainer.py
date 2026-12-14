"""
OneRec CLM Trainer - Causal Language Modeling (OpenOneRec-style).

Trains the LLM on flat token streams: one user sequence = one training sample.
Each item is represented as codebook tokens separated by <|item_sep|>.
Standard causal LM loss at every position.
"""
from functools import partial
from typing import List

import gin
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_cosine_schedule_with_warmup

from genrec.core.decoding import resolve_codebook_tokens
from genrec.core.engine import TrainConfig, TrainerEngine, updates_per_epoch
from genrec.core.evaluation import local_eval_rows
from genrec.data.amazon_onerec_clm import AmazonOneRecCLMDataset
from genrec.models.onerec import OneRec
from genrec.modules.metrics import SemanticIdItemMapper, TopKAccumulator
from genrec.modules.utils import get_run_split, parse_config, setup_logger
from genrec.trainers.llm_evaluation import ConstrainedDecodingHelper, sync_task_counts
from genrec.trainers.llm_setup import (
    build_codebook_model,
    generation_context,
    make_hf_checkpoint_callbacks,
)
from genrec.trainers.loaders import SequenceEvalLoaders, make_dataloader
from genrec.trainers.trainer_utils import set_seed, setup_accelerator, setup_wandb


class CLMTokenMapper:
    """Precomputes codebook token ID mappings for CLM format."""

    def __init__(self, tokenizer, num_codebooks: int, codebook_size: int, *, token_id_map=None):
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.pad_id = tokenizer.pad_token_id
        self.eos_id = tokenizer.eos_token_id
        self.item_sep_id = tokenizer.convert_tokens_to_ids("<|item_sep|>")

        if token_id_map is None:
            token_id_map = resolve_codebook_tokens(tokenizer, num_codebooks, codebook_size)
        if len(token_id_map) != num_codebooks * codebook_size:
            raise ValueError("missing codebook tokens in the checkpoint vocabulary")
        # Workers only need Python IDs. Keep device tensors out of the collator.
        self.codebook_token_ids = [
            {code: token_id_map[layer, code] for code in range(codebook_size)}
            for layer in range(num_codebooks)
        ]

    def item_to_tokens(self, sem_ids: List[int]) -> List[int]:
        """Convert one item's semantic IDs to token IDs."""
        return [self.codebook_token_ids[c][code] for c, code in enumerate(sem_ids)]

    def sequence_to_tokens(self, item_ids: List[int], sem_ids_list: List[List[int]]) -> List[int]:
        """Convert a sequence of item IDs to a flat CLM token stream.

        Format: C0 C1 C2 <sep> C0 C1 C2 <sep> ... C0 C1 C2
        No separator after last item.
        """
        tokens = []
        for i, item_id in enumerate(item_ids):
            sem_ids = sem_ids_list[item_id] if item_id < len(sem_ids_list) else [0] * self.num_codebooks
            tokens.extend(self.item_to_tokens(sem_ids))
            if i < len(item_ids) - 1:
                tokens.append(self.item_sep_id)
        return tokens


class CLMConstrainedDecodingHelper(ConstrainedDecodingHelper):
    """CLM uses the same SID vocabulary without an instruction marker."""

    def __init__(self, num_codebooks: int, codebook_size: int, tokenizer):
        super().__init__(num_codebooks, codebook_size, tokenizer, response_marker=None)


def clm_collate_fn(batch, token_mapper, sem_ids_list, max_length=512):
    """Collate function for CLM training.

    Converts item_seq → flat token stream + EOS, right-pads.
    Labels = input_ids with padding masked to -100 (HF CausalLM shifts internally).
    """
    all_input_ids = []

    for sample in batch:
        item_seq = sample['item_seq']
        # Truncate to max_seq_len most recent items
        token_ids = token_mapper.sequence_to_tokens(item_seq, sem_ids_list)
        token_ids.append(token_mapper.eos_id)
        # Truncate from LEFT if too long (keep recent items)
        if len(token_ids) > max_length:
            token_ids = token_ids[-max_length:]
        all_input_ids.append(token_ids)

    max_len = min(max(len(ids) for ids in all_input_ids), max_length)

    padded_input_ids = []
    padded_labels = []
    attention_masks = []

    for ids in all_input_ids:
        pad_len = max_len - len(ids)
        padded_input_ids.append(ids + [token_mapper.pad_id] * pad_len)
        padded_labels.append(ids + [-100] * pad_len)
        attention_masks.append([1] * len(ids) + [0] * pad_len)

    return {
        'input_ids': torch.tensor(padded_input_ids, dtype=torch.long),
        'attention_mask': torch.tensor(attention_masks, dtype=torch.long),
        'labels': torch.tensor(padded_labels, dtype=torch.long),
    }


def clm_eval_collate_fn(batch, token_mapper, sem_ids_list, max_length=512, num_codebooks=3):
    """Collate function for CLM evaluation.

    History → token stream + trailing <|item_sep|> (to trigger next-item prediction).
    Left-pads for decoder generation.
    """
    all_token_ids = []
    target_sem_ids = []
    target_items = []
    tasks = []

    for sample in batch:
        history = sample['item_seq']
        # Build CLM prefix with trailing separator
        tokens = token_mapper.sequence_to_tokens(history, sem_ids_list)
        tokens.append(token_mapper.item_sep_id)  # signal: "predict next item"
        # Truncate from left
        if len(tokens) > max_length:
            tokens = tokens[-max_length:]
        all_token_ids.append(tokens)
        target_sem_ids.append(sample.get('target_sem_ids', [0] * num_codebooks))
        target_items.append(sample.get('target', -1))
        tasks.append('seqrec')

    max_len = min(max(len(ids) for ids in all_token_ids), max_length)

    # Left-pad for generation
    padded_ids = []
    attention_masks = []
    for ids in all_token_ids:
        pad_len = max_len - len(ids)
        padded_ids.append([token_mapper.pad_id] * pad_len + ids)
        attention_masks.append([0] * pad_len + [1] * len(ids))

    return {
        'input_ids': torch.tensor(padded_ids, dtype=torch.long),
        'attention_mask': torch.tensor(attention_masks, dtype=torch.long),
        'target_sem_ids': torch.tensor(target_sem_ids, dtype=torch.long),
        'target_items': torch.tensor(target_items, dtype=torch.long),
        'tasks': tasks,
    }


def evaluate_clm(model, dataloader, accelerator, helper, num_codebooks,
                  beam_width=10, logger=None, epoch=0, item_mapper=None):
    """Evaluate CLM model using constrained beam search."""
    if item_mapper is None:
        raise ValueError("item_mapper is required for honest item-level evaluation")
    model.eval()
    device = accelerator.device
    metrics = {'correct': [0] * num_codebooks, 'total': 0, 'exact': 0}
    topk_acc = TopKAccumulator(ks=[1, 5, 10])
    sid_topk_acc = TopKAccumulator(ks=[1, 5, 10])

    raw_model = accelerator.unwrap_model(model)

    helper.to(device)
    with generation_context(model):
        for data in tqdm(dataloader, desc="Evaluating", disable=not accelerator.is_main_process):
            inp = data['input_ids'].to(device)
            attn = data['attention_mask'].to(device)
            tgt = data['target_sem_ids'].to(device)
            target_items = data['target_items'].to(device)
            if (target_items < 0).any():
                raise ValueError("CLM eval batch is missing raw target item IDs")
            N = local_eval_rows(accelerator, inp.size(0))

            pred_ids, _ = raw_model.generate_constrained_beam(
                inp, attn, helper.position_mask, helper.code_map,
                num_codebooks, beam_width=beam_width, topk=beam_width,
            )

            # Metrics
            pred_ids, tgt, target_items = pred_ids[:N], tgt[:N], target_items[:N]
            top1 = pred_ids[:, 0, :]  # [N, num_codebooks]
            per_code_match = (top1 == tgt)
            exact_match = per_code_match.all(dim=-1)

            for c in range(num_codebooks):
                metrics['correct'][c] += per_code_match[:, c].sum().item()
            metrics['total'] += N
            metrics['exact'] += exact_match.sum().item()

            pred_items = item_mapper.map_predictions(pred_ids)
            topk_acc.accumulate(
                target_items.unsqueeze(-1), pred_items.unsqueeze(-1)
            )
            sid_topk_acc.accumulate(tgt, pred_ids)

    # All-reduce the top-k counts BEFORE computing ratios — otherwise the
    # returned Recall@K/NDCG@K cover only this rank's shard, and the is_best/
    # need_test decisions derived from them diverge across ranks (NCCL hang).
    topk_acc.sync_across_processes(accelerator)
    topk_metrics = topk_acc.reduce()
    sid_topk_acc.sync_across_processes(accelerator)
    metrics['sid_topk'] = sid_topk_acc.reduce()

    sync_task_counts(accelerator, metrics)

    return metrics, topk_metrics


def log_clm_metrics(metrics, topk_metrics, num_codebooks, epoch, logger, wandb_log=False,
                    prefix="eval", *, log_topk=True):
    """Log evaluation metrics."""
    total = metrics['total']
    if total == 0:
        return

    c_accs = [metrics['correct'][c] / total for c in range(num_codebooks)]
    exact = metrics['exact'] / total

    logger.info(f"Epoch {epoch} - exact={exact:.4f}, " +
                ", ".join([f"c{c}={c_accs[c]:.4f}" for c in range(num_codebooks)]))
    logger.info(f"Epoch {epoch} - TopK (ITEM-level): " +
                ", ".join([f"{k}={v:.4f}" for k, v in topk_metrics.items()]))
    sid_topk = metrics.get('sid_topk', {})
    if sid_topk:
        logger.info(f"Epoch {epoch} - TopK (SID-level pre-dedup diagnostic): " +
                    ", ".join([f"{k}={v:.4f}" for k, v in sid_topk.items()]))

    if wandb_log:
        import wandb

        log_dict = {"epoch": epoch, f"{prefix}/exact": exact}
        for c in range(num_codebooks):
            log_dict[f"{prefix}/c{c}"] = c_accs[c]
        if log_topk:
            log_dict.update({f"{prefix}/{k}": v for k, v in topk_metrics.items()})
        for k, v in metrics.get('sid_topk', {}).items():
            log_dict[f"{prefix}/sid_ref_{k}"] = v
        wandb.log(log_dict)


@gin.configurable
def train_clm(
    epochs=5, batch_size=32, learning_rate=5e-5, weight_decay=0.01,
    warmup_steps=50, gradient_accumulate_every=2, max_length=256,
    pretrained_path="Qwen/Qwen2.5-1.5B", use_lora=False,
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    num_codebooks=3, codebook_size=256,
    dataset=None, dataset_folder="dataset/amazon", max_seq_len=50,
    do_eval=True, eval_every_epoch=1, eval_batch_size=64, eval_beam_width=10,
    save_dir_root="out/onerec/amazon/{split}/clm", save_every_epoch=1,
    wandb_logging=False, wandb_project="onerec_clm", wandb_run_name=None, wandb_log_interval=10,
    split_batches=True, amp=True, mixed_precision_type="bf16",
    max_train_samples=0, max_eval_samples=0, debug_logging=False,
    eval_only=False, checkpoint_path=None,
    early_stopping_patience=3,
    seed=42, num_workers=4,
):
    """Train OneRec CLM model."""
    _run_config = dict(locals())
    logger = setup_logger(save_dir_root)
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
        setup_wandb(
            project=wandb_project,
            run_name=wandb_run_name,
            config=_run_config,
            step_metrics={"train/*": "global_step", "eval/*": "epoch"},
        )

    # Model setup
    model = build_codebook_model(
        OneRec, pretrained_path=pretrained_path, checkpoint_path=checkpoint_path,
        num_codebooks=num_codebooks, codebook_size=codebook_size,
        accelerator=accelerator, logger=logger, eval_only=eval_only,
        use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        add_item_separator=True,
    )
    tokenizer = model.tokenizer
    helper = CLMConstrainedDecodingHelper(num_codebooks, codebook_size, tokenizer)
    token_mapper = CLMTokenMapper(
        tokenizer, num_codebooks, codebook_size, token_id_map=helper.token_id_map,
    )

    # Dataset setup (gin may bind another class via train_clm.dataset)
    dataset_cls = dataset or AmazonOneRecCLMDataset
    ds_kwargs = dict(root=dataset_folder, max_seq_len=max_seq_len)
    train_ds = dataset_cls(train_test_split="train", **ds_kwargs)
    _run_config["evaluation_protocol"] = train_ds.evaluation_protocol

    sem_ids_list = train_ds.sem_ids_list  # shared across splits
    item_mapper = SemanticIdItemMapper.from_dataset(train_ds)
    logger.info(
        "Honest SID resolver: most_popular(training-only), unique=%d/%d, "
        "collision_rate=%.2f%%, max_group=%d",
        item_mapper.num_unique_sids, item_mapper.num_items,
        100.0 * item_mapper.collision_rate, item_mapper.max_collision_group,
    )

    if max_train_samples > 0:
        train_ds.samples = train_ds.samples[:max_train_samples]
        logger.info(f"Limited train samples to {len(train_ds.samples)}")

    collate_args = dict(token_mapper=token_mapper, sem_ids_list=sem_ids_list, max_length=max_length)
    collate_train = partial(clm_collate_fn, **collate_args)
    collate_eval = partial(clm_eval_collate_fn, num_codebooks=num_codebooks, **collate_args)

    eval_loaders = SequenceEvalLoaders(
        train_ds, dataset_cls, ds_kwargs, collate_eval, eval_batch_size, num_workers, accelerator,
        max_samples=max_eval_samples,
    )
    valid_dl = eval_loaders.valid() if do_eval or eval_only else None
    if eval_only:
        model = accelerator.prepare(model)
        logger.info("Running eval-only mode...")
        metrics, topk = evaluate_clm(model, valid_dl, accelerator, helper,
                                     num_codebooks, eval_beam_width, logger, 0,
                                     item_mapper=item_mapper)
        if accelerator.is_main_process:
            log_clm_metrics(metrics, topk, num_codebooks, 0, logger)
        accelerator.wait_for_everyone()
        return

    train_dl = make_dataloader(train_ds, batch_size=batch_size, drop_last=True, shuffle=True,
                          num_workers=num_workers, pin_memory=True, collate_fn=collate_train)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    train_dl = accelerator.prepare(train_dl)

    total_steps = updates_per_epoch(len(train_dl), gradient_accumulate_every) * epochs
    logger.info(f"Total steps: {total_steps}, Warmup: {warmup_steps}")
    logger.info("Training samples: %d", len(train_ds))

    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)
    logger.info(f"Device: {device}, Params: {sum(p.numel() for p in model.parameters()):,}, "
                f"Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    epoch_index = 0
    selected_epoch = -1
    test_details = {}

    def train_step(mdl, batch):
        return mdl(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        ).loss

    def on_step_end(epoch, step, loss):
        nonlocal epoch_index
        epoch_index = epoch

    def on_valid_end(epoch, step, metrics, selected):
        nonlocal selected_epoch
        if selected:
            selected_epoch = epoch

    def eval_fn(mdl, loader, acc):
        is_test = loader is not valid_dl
        epoch = selected_epoch if is_test else epoch_index
        metrics, topk = evaluate_clm(
            mdl, loader, acc, helper, num_codebooks, eval_beam_width, logger, epoch,
            item_mapper=item_mapper,
        )
        if is_test:
            test_details["sid_reference_metrics"] = dict(metrics.get("sid_topk", {}))
            test_details["test_exact"] = metrics["exact"] / max(metrics["total"], 1)
        if acc.is_main_process:
            logger.info("--- Test (one-shot after validation selection) ---" if is_test else "--- Valid ---")
            log_clm_metrics(
                metrics, topk, num_codebooks, epoch, logger, wandb_log=wandb_logging,
                prefix="test" if is_test else "eval", log_topk=False,
            )
        return topk

    save_ckpt, load_best = make_hf_checkpoint_callbacks(accelerator, save_dir_root, logger)
    cfg = TrainConfig(
        model_name="onerec_clm", split=get_run_split(),
        evaluation_protocol=train_ds.evaluation_protocol, save_dir=save_dir_root,
        epochs=epochs, batch_size=batch_size, eval_batch_size=eval_batch_size,
        learning_rate=learning_rate, weight_decay=weight_decay,
        gradient_accumulation_steps=gradient_accumulate_every, max_grad_norm=1.0,
        do_eval=do_eval, eval_every_epoch=eval_every_epoch, save_every_epoch=save_every_epoch,
        save_final=True, patience=early_stopping_patience, scheduler_step_on="step",
        amp=amp, mixed_precision=mixed_precision_type, seed=seed, log_interval=wandb_log_interval,
        wandb_logging=wandb_logging, wandb_project=wandb_project, wandb_run_name=wandb_run_name,
    )
    TrainerEngine(cfg, accelerator, logger).fit(
        model=model, optimizer=optimizer, scheduler=lr_scheduler,
        train_loader=train_dl, valid_loader=valid_dl, test_loader_factory=eval_loaders.test,
        train_step_fn=train_step, eval_fn=eval_fn, on_step_end=on_step_end, on_valid_end=on_valid_end,
        save_checkpoint_fn=save_ckpt, load_best_fn=load_best, run_config=_run_config,
        results_extra={
            "test_policy": "one_shot_after_validation_selection",
            "evaluation_level": "item", "sid_resolution": "most_popular_training_only",
        },
        results_extra_fn=lambda: test_details,
    )
    accelerator.end_training()


if __name__ == "__main__":
    parse_config()
    train_clm()
