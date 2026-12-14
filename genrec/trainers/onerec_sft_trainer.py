"""
OneRec SFT Trainer - Stage 2 of OneRec pipeline.

Trains the LLM with 4 tasks: sidsft, title2sid, sid2title, fusionseqrec.
Uses the unified :class:`TrainerEngine` and shares collate, constrained
decoding and evaluation with LCRec through the LLM helper modules.
"""
from functools import partial
from typing import Any, Dict

import gin
from torch.nn import functional as F
from torch.optim import AdamW
from transformers.optimization import get_cosine_schedule_with_warmup

from genrec.core.engine import TrainConfig, TrainerEngine, updates_per_epoch
from genrec.data.eval_prompts import recorded_test_loader
from genrec.models.onerec import OneRec
from genrec.modules.metrics import SemanticIdItemMapper
from genrec.modules.prefix_trie import PrefixTrie
from genrec.modules.utils import get_run_split, parse_config, setup_logger
from genrec.trainers.llm_batches import onerec_collate_fn
from genrec.trainers.llm_evaluation import ConstrainedDecodingHelper, evaluate, log_metrics
from genrec.trainers.llm_setup import build_codebook_model, make_hf_checkpoint_callbacks
from genrec.trainers.loaders import SequenceEvalLoaders, make_dataloader
from genrec.trainers.trainer_utils import set_seed, setup_accelerator, setup_wandb


def evaluate_onerec(
    model,
    dataloader,
    accelerator,
    tokenizer,
    helper,
    num_codebooks,
    beam_width=10,
    logger=None,
    epoch=0,
    debug=False,
    eval_tasks=None,
    item_mapper=None,
    prefix_trie=None,
):
    """Evaluate OneRec model via shared constrained-decoding evaluator."""
    if eval_tasks is None:
        eval_tasks = {"seqrec", "item2index"}
    return evaluate(
        model, dataloader, accelerator, tokenizer, helper,
        num_codebooks, beam_width, logger, epoch, debug, eval_tasks=eval_tasks,
        item_mapper=item_mapper, prefix_trie=prefix_trie,
    )


@gin.configurable
def train_sft(
    epochs=4, batch_size=8, learning_rate=3e-4, weight_decay=0.01,
    warmup_steps=20, warmup_ratio=0.0, adam_beta2=0.999,
    gradient_accumulate_every=2, max_length=512,
    pretrained_path="Qwen/Qwen2.5-1.5B", use_lora=True,
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    num_codebooks=3, codebook_size=8192,
    dataset=None, dataset_folder="dataset/amazon2023", max_seq_len=20, max_text_len=128,
    do_eval=True, eval_every_epoch=1, eval_batch_size=64, eval_beam_width=10,
    save_dir_root="out/onerec/amazon2023/{split}/sft", save_every_epoch=1,
    wandb_logging=False, wandb_project="onerec_sft", wandb_run_name=None, wandb_log_interval=10,
    split_batches=True, amp=True, mixed_precision_type="bf16",
    max_train_samples=0, max_eval_samples=0, debug_logging=False,
    eval_only=False, checkpoint_path=None,
    # OneRec-specific
    early_stopping_patience=3,
    attention_dropout=0.0,
    label_smoothing=0.0,
    enabled_tasks=None,
    seed=42, num_workers=4,
):
    """Train OneRec SFT model via the unified TrainerEngine."""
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

    model = build_codebook_model(
        OneRec, pretrained_path=pretrained_path, checkpoint_path=checkpoint_path,
        num_codebooks=num_codebooks, codebook_size=codebook_size,
        accelerator=accelerator, logger=logger, eval_only=eval_only,
        use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        attention_dropout=attention_dropout,
    )
    tokenizer = model.tokenizer

    ds_kwargs = dict(root=dataset_folder, max_seq_len=max_seq_len, max_text_len=max_text_len)
    train_ds = dataset(train_test_split="train", **ds_kwargs)
    _run_config["evaluation_protocol"] = train_ds.evaluation_protocol
    item_mapper = SemanticIdItemMapper.from_dataset(train_ds)
    prefix_trie = PrefixTrie(train_ds.sem_ids_list, num_codebooks, codebook_size, tokenizer)
    helper = ConstrainedDecodingHelper(
        num_codebooks, codebook_size, tokenizer, token_id_map=prefix_trie.token_id_map,
    )
    logger.info(
        "Honest SID resolver: most_popular(training-only), unique=%d/%d, collision_rate=%.2f%%, max_group=%d",
        item_mapper.num_unique_sids, item_mapper.num_items,
        100.0 * item_mapper.collision_rate, item_mapper.max_collision_group,
    )

    if max_train_samples > 0:
        train_ds.samples = train_ds.samples[:max_train_samples]
        logger.info(f"Limited train samples to {len(train_ds.samples)}")

    collate_train = partial(onerec_collate_fn, tokenizer=tokenizer, max_length=max_length,
                            num_codebooks=num_codebooks, is_eval=False)
    collate_eval = partial(onerec_collate_fn, tokenizer=tokenizer, max_length=max_length,
                            num_codebooks=num_codebooks, is_eval=True)

    eval_loaders = SequenceEvalLoaders(
        train_ds, dataset, ds_kwargs, collate_eval, eval_batch_size, num_workers, accelerator,
        max_samples=max_eval_samples,
    )
    valid_dl = eval_loaders.valid() if do_eval or eval_only else None
    if eval_only:
        model = accelerator.prepare(model)
        logger.info("Running eval-only mode...")
        metrics, topk = evaluate_onerec(
            model, valid_dl, accelerator, tokenizer, helper,
            num_codebooks, eval_beam_width, logger, 0, debug_logging,
            item_mapper=item_mapper, prefix_trie=prefix_trie,
        )
        if accelerator.is_main_process:
            log_metrics(metrics, topk, num_codebooks, 0, logger)
        accelerator.wait_for_everyone()
        return

    train_dl = make_dataloader(train_ds, batch_size=batch_size, drop_last=True, shuffle=True, num_workers=num_workers, pin_memory=True, collate_fn=collate_train)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, adam_beta2))
    train_dl = accelerator.prepare(train_dl)

    total_steps = updates_per_epoch(len(train_dl), gradient_accumulate_every) * epochs
    num_warmup = int(total_steps * warmup_ratio) if warmup_ratio > 0 else warmup_steps
    logger.info(f"Total steps: {total_steps}, Warmup: {num_warmup} (ratio={warmup_ratio}, beta2={adam_beta2})")

    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup, total_steps)
    model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)
    logger.info(
        f"Device: {device}, Params: {sum(p.numel() for p in model.parameters()):,}, "
        f"Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )

    eval_state: Dict[str, Any] = {"epoch": 0, "last_metrics": {}}

    def train_step(mdl, data):
        if label_smoothing > 0:
            outputs = mdl(input_ids=data["input_ids"], attention_mask=data["attention_mask"])
            logits = outputs.logits[:, :-1, :].contiguous()
            labels = data["labels"][:, 1:].contiguous()
            return F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
        return mdl(
            input_ids=data["input_ids"],
            attention_mask=data["attention_mask"],
            labels=data["labels"],
        ).loss

    def eval_fn(mdl, dl, acc):
        metrics, topk = evaluate_onerec(
            mdl, dl, acc, tokenizer, helper,
            num_codebooks, eval_beam_width, logger, eval_state["epoch"], debug_logging,
            item_mapper=item_mapper, prefix_trie=prefix_trie,
        )
        eval_state["last_metrics"] = metrics
        if acc.is_main_process:
            log_metrics(metrics, topk, num_codebooks, eval_state["epoch"], logger, wandb_log=False)
        return topk

    save_ckpt, load_best = make_hf_checkpoint_callbacks(
        accelerator, save_dir_root, logger, fsdp_collective=True
    )

    cfg = TrainConfig(
        model_name="onerec_sft",
        split=get_run_split(),
        evaluation_protocol=train_ds.evaluation_protocol,
        save_dir=save_dir_root,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        gradient_accumulation_steps=gradient_accumulate_every,
        max_grad_norm=1.0,
        do_eval=do_eval,
        eval_every_epoch=eval_every_epoch,
        save_every_epoch=save_every_epoch,
        save_final=True,
        patience=early_stopping_patience,
        monitor_metric="Recall@10",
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
    engine.fit(
        model=model,
        optimizer=optimizer,
        train_loader=train_dl,
        valid_loader=valid_dl,
        test_loader_factory=recorded_test_loader(
            eval_loaders.test, valid_dl, item_mapper, _run_config,
            beam_width=eval_beam_width, max_length=max_length, logger=logger,
        ),
        train_step_fn=train_step,
        eval_fn=eval_fn,
        scheduler=lr_scheduler,
        on_step_end=lambda epoch, _step, _loss: eval_state.__setitem__("epoch", epoch),
        save_checkpoint_fn=save_ckpt,
        load_best_fn=load_best,
        run_config=_run_config,
        results_extra_fn=lambda: {
            "evaluation_level": "item",
            "sid_resolution": "most_popular_training_only",
            "sid_reference_metrics": dict(eval_state["last_metrics"].get("sid_topk", {})),
            "task_exact": {
                task: (eval_state["last_metrics"][task]["exact"] / eval_state["last_metrics"][task]["total"])
                for task in ("seqrec", "item2index")
                if task in eval_state["last_metrics"] and eval_state["last_metrics"][task].get("total", 0) > 0
            },
        },
        save_results=True,
    )
    accelerator.end_training()


if __name__ == "__main__":
    parse_config()
    train_sft()
