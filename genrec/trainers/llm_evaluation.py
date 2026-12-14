"""Shared codebook masks and instruction evaluation for LCRec and OneRec."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from tqdm import tqdm

from genrec.core.decoding import generated_suffix, resolve_codebook_tokens
from genrec.core.evaluation import TopKEvaluator, local_eval_rows
from genrec.modules.metrics import TopKAccumulator
from genrec.trainers.llm_setup import generation_context


@dataclass
class ConstrainedDecodingHelper:
    """Helper for constrained decoding with codebook tokens."""

    num_codebooks: int
    codebook_size: int
    tokenizer: Any
    allowed_tokens: dict[int, set[int]] = field(default_factory=dict)
    all_codebook_tokens: set[int] = field(default_factory=set)
    response_marker_ids: list[int] = field(default_factory=list)
    pattern: re.Pattern | None = None
    token_id_map: dict[tuple[int, int], int] | None = None
    response_marker: str | None = "### Response:"

    def __post_init__(self):
        if self.token_id_map is None:
            self.token_id_map = resolve_codebook_tokens(
                self.tokenizer, self.num_codebooks, self.codebook_size
            )
        if len(self.token_id_map) != self.num_codebooks * self.codebook_size:
            raise ValueError("missing codebook tokens in the checkpoint vocabulary")
        vocab_size = len(self.tokenizer)
        self.position_mask = torch.zeros(self.num_codebooks + 1, vocab_size, dtype=torch.bool)
        self.code_map = torch.full((self.num_codebooks, vocab_size), -1, dtype=torch.long)
        codes = torch.arange(self.codebook_size)
        for layer in range(self.num_codebooks):
            ids = [self.token_id_map[layer, code] for code in range(self.codebook_size)]
            self.allowed_tokens[layer] = set(ids)
            self.all_codebook_tokens.update(ids)
            self.position_mask[layer, ids] = True
            self.code_map[layer, ids] = codes

        eos_id = self.tokenizer.eos_token_id
        if eos_id is None or not 0 <= eos_id < vocab_size:
            raise ValueError("constrained decoding requires a valid EOS token")
        self.allowed_tokens[self.num_codebooks] = {eos_id}
        self.position_mask[self.num_codebooks, eos_id] = True

        if self.response_marker:
            self.response_marker_ids = self.tokenizer(
                self.response_marker, add_special_tokens=False
            ).input_ids
        self.pattern = re.compile(r"<C(\d+)_(\d+)>")

    def to(self, device) -> ConstrainedDecodingHelper:
        """Move precomputed masks to device in-place. Idempotent."""
        if self.position_mask.device != device:
            self.position_mask = self.position_mask.to(device)
        if self.code_map.device != device:
            self.code_map = self.code_map.to(device)
        return self

    def get_prefix_allowed_tokens_fn(self, prompt_len: int | None = None) -> Callable:
        def fn(batch_id: int, input_ids: torch.Tensor) -> list[int]:
            generated = generated_suffix(
                input_ids, prompt_len, self.response_marker_ids, self.all_codebook_tokens
            )
            return list(self.allowed_tokens[min(len(generated), self.num_codebooks)])

        return fn

    def extract_sem_ids(self, text: str) -> list[int] | None:
        matches = self.pattern.findall(text)
        return (
            [int(matches[i][1]) for i in range(self.num_codebooks)]
            if len(matches) >= self.num_codebooks
            else None
        )


def sync_task_counts(accelerator, *tasks):
    """Sum all per-code and exact-match counts with one integer collective."""
    if accelerator.num_processes == 1:
        return
    counts = []
    for task in tasks:
        counts.extend(task.get("correct", []))
        counts.extend([task["total"], task["exact"]])
    local = torch.tensor(counts, device=accelerator.device, dtype=torch.long)
    totals = iter(accelerator.reduce(local, reduction="sum").tolist())
    for task in tasks:
        if "correct" in task:
            task["correct"] = [next(totals) for _ in task["correct"]]
        task["total"], task["exact"] = next(totals), next(totals)


def evaluate(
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
    on_seqrec_batch=None,
):
    """Run evaluation on dataloader with vectorized item-level TopK metrics."""
    model.eval()
    device = accelerator.device
    metrics = {
        k: {"correct": [0] * num_codebooks, "total": 0, "exact": 0}
        for k in ["seqrec", "item2index"]
    }
    metrics["index2item"] = {"total": 0, "exact": 0}
    if item_mapper is None:
        raise ValueError("item_mapper is required for honest item-level evaluation")
    item_eval = TopKEvaluator(ks=(1, 5, 10))
    sid_topk_acc = TopKAccumulator(ks=[1, 5, 10])
    debug_count = 0
    task_timings: dict[str, float] = {k: 0.0 for k in ("seqrec", "item2index", "index2item")}
    eval_t0 = time.time()

    raw_model = accelerator.unwrap_model(model)
    has_custom_beam = hasattr(raw_model, "generate_constrained_beam")
    constraints = prefix_trie if prefix_trie is not None else helper

    helper.to(device)

    def generate_hf(input_ids, attn_mask, max_new, use_beam=False, constrained=True):
        kwargs = dict(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            early_stopping=True,
            use_cache=True,
        )
        if use_beam:
            kwargs.update(num_beams=beam_width, num_return_sequences=beam_width)
        if constrained:
            kwargs["prefix_allowed_tokens_fn"] = constraints.get_prefix_allowed_tokens_fn(
                prompt_len=input_ids.shape[1]
            )
        return raw_model.model.generate(**kwargs)

    with generation_context(model):
        for data in tqdm(dataloader, desc="Evaluating", disable=not accelerator.is_main_process):
            tasks = data["tasks"]
            count = local_eval_rows(accelerator, len(tasks))
            if count < len(tasks):
                tasks = tasks[:count] + [None] * (len(tasks) - count)

            if eval_tasks is None or "seqrec" in eval_tasks:
                mask = torch.tensor([t == "seqrec" for t in tasks])
                if mask.any():
                    _t = time.time()
                    inp = data["input_ids"][mask].to(device)
                    attn = data["attention_mask"][mask].to(device)
                    tgt = data["target_sem_ids"][mask].to(device)
                    target_items = data["target_items"][mask].to(device)
                    if (target_items < 0).any():
                        raise ValueError("seqrec batch is missing raw target item IDs")
                    N = inp.size(0)

                    if has_custom_beam:
                        pred_ids, _ = raw_model.generate_constrained_beam(
                            inp,
                            attn,
                            helper.position_mask,
                            helper.code_map,
                            num_codebooks,
                            beam_width=beam_width,
                            topk=beam_width,
                            prefix_trie=prefix_trie,
                        )
                    else:
                        gen = generate_hf(
                            inp, attn, num_codebooks + 1, use_beam=True, constrained=True
                        )
                        inp_len = inp.size(1)
                        pred_list = []
                        for i in range(N):
                            preds = []
                            for k in range(beam_width):
                                idx = i * beam_width + k
                                if idx < gen.size(0):
                                    sem = helper.extract_sem_ids(
                                        tokenizer.decode(
                                            gen[idx, inp_len:], skip_special_tokens=False
                                        )
                                    )
                                    if sem:
                                        preds.append(sem)
                            while len(preds) < beam_width:
                                preds.append([0] * num_codebooks)
                            pred_list.append(preds)
                        pred_ids = torch.tensor(pred_list, device=device, dtype=torch.long)

                    top1 = pred_ids[:, 0, :]
                    per_code_match = top1 == tgt
                    exact_match = per_code_match.all(dim=-1)
                    for c in range(num_codebooks):
                        metrics["seqrec"]["correct"][c] += per_code_match[:, c].sum().item()
                    metrics["seqrec"]["total"] += N
                    metrics["seqrec"]["exact"] += exact_match.sum().item()

                    pred_items = item_mapper.map_predictions(pred_ids)
                    item_eval.update(target_items, pred_items)
                    if on_seqrec_batch is not None:
                        on_seqrec_batch(inp, attn, target_items, pred_items)
                    sid_topk_acc.accumulate(tgt, pred_ids)

                    if debug and debug_count < 3 and accelerator.is_main_process and logger:
                        for i in range(min(3 - debug_count, N)):
                            logger.debug(
                                f"[Epoch {epoch}] Sample {debug_count}: Target={tgt[i].tolist()}, Pred={top1[i].tolist()}"
                            )
                            debug_count += 1
                    task_timings["seqrec"] += time.time() - _t

            if eval_tasks is None or "item2index" in eval_tasks:
                mask = torch.tensor([t == "item2index" for t in tasks])
                if mask.any():
                    _t = time.time()
                    inp = data["input_ids"][mask].to(device)
                    attn = data["attention_mask"][mask].to(device)
                    tgt = data["target_sem_ids"][mask].to(device)
                    N = inp.size(0)

                    if has_custom_beam:
                        pred_ids, _ = raw_model.generate_constrained_beam(
                            inp,
                            attn,
                            helper.position_mask,
                            helper.code_map,
                            num_codebooks,
                            beam_width=1,
                            topk=1,
                            prefix_trie=prefix_trie,
                        )
                        pred = pred_ids[:, 0, :]
                    else:
                        gen = generate_hf(inp, attn, num_codebooks + 1, constrained=True)
                        inp_len = inp.size(1)
                        pred_list = []
                        for i in range(N):
                            sem = helper.extract_sem_ids(
                                tokenizer.decode(gen[i, inp_len:], skip_special_tokens=False)
                            )
                            pred_list.append(sem if sem else [0] * num_codebooks)
                        pred = torch.tensor(pred_list, device=device, dtype=torch.long)

                    per_code_match = pred == tgt
                    exact_match = per_code_match.all(dim=-1)
                    for c in range(num_codebooks):
                        metrics["item2index"]["correct"][c] += per_code_match[:, c].sum().item()
                    metrics["item2index"]["total"] += N
                    metrics["item2index"]["exact"] += exact_match.sum().item()
                    task_timings["item2index"] += time.time() - _t

            if eval_tasks is None or "index2item" in eval_tasks:
                mask = torch.tensor([t == "index2item" for t in tasks])
                if mask.any():
                    _t = time.time()
                    inp, attn = (
                        data["input_ids"][mask].to(device),
                        data["attention_mask"][mask].to(device),
                    )
                    labels = data.get("labels")
                    labels = labels[mask] if labels is not None else None
                    references = data.get("responses")
                    if references is not None:
                        references = [
                            text for task, text in zip(tasks, references) if task == "index2item"
                        ]
                    elif labels is not None:
                        references = [
                            tokenizer.decode(row[row != -100], skip_special_tokens=True)
                            for row in labels
                        ]
                    else:
                        raise ValueError("index2item evaluation requires reference text or labels")
                    gen = generate_hf(inp, attn, 50, constrained=False)
                    for i, reference in enumerate(references):
                        tgt_text = reference.strip().lower()
                        gen_text = (
                            tokenizer.decode(gen[i, inp.size(1) :], skip_special_tokens=True)
                            .strip()
                            .lower()
                        )
                        metrics["index2item"]["total"] += 1
                        if tgt_text and gen_text and tgt_text in gen_text:
                            metrics["index2item"]["exact"] += 1
                    task_timings["index2item"] += time.time() - _t

    item_eval.sync(accelerator)
    topk_metrics = item_eval.compute()
    sid_topk_acc.sync_across_processes(accelerator)
    metrics["sid_topk"] = sid_topk_acc.reduce()

    sync_task_counts(accelerator, metrics["seqrec"], metrics["item2index"], metrics["index2item"])

    if accelerator.is_main_process and logger:
        total_s = time.time() - eval_t0
        parts = ", ".join(f"{k}={v:.1f}s" for k, v in task_timings.items() if v > 0)
        logger.info(f"[eval timing] epoch={epoch} total={total_s:.1f}s ({parts})")

    return metrics, topk_metrics


def log_metrics(metrics, topk_metrics, num_codebooks, epoch, logger, wandb_log=False):
    """Log evaluation metrics."""
    log_dict = {"epoch": epoch}

    for task in ["seqrec", "item2index"]:
        total = metrics[task]["total"]
        if total > 0:
            c_accs = [metrics[task]["correct"][c] / total for c in range(num_codebooks)]
            exact = metrics[task]["exact"] / total
            logger.info(
                f"Epoch {epoch} - {task}: exact={exact:.4f}, "
                + ", ".join(f"c{c}={c_accs[c]:.4f}" for c in range(num_codebooks))
            )
            log_dict[f"eval/{task}_exact"] = exact
            for c in range(num_codebooks):
                log_dict[f"eval/{task}_c{c}"] = c_accs[c]

    if metrics["seqrec"]["total"] > 0:
        logger.info(
            f"Epoch {epoch} - seqrec TopK (ITEM-level): "
            + ", ".join(f"{k}={v:.4f}" for k, v in topk_metrics.items())
        )
        sid_topk = metrics.get("sid_topk", {})
        if sid_topk:
            logger.info(
                f"Epoch {epoch} - seqrec TopK (SID-level pre-resolution diagnostic): "
                + ", ".join(f"{k}={v:.4f}" for k, v in sid_topk.items())
            )
        for k, v in topk_metrics.items():
            log_dict[f"eval/seqrec_{k}"] = v
        for k, v in sid_topk.items():
            log_dict[f"eval/seqrec_sid_ref_{k}"] = v

    if metrics["index2item"]["total"] > 0:
        rate = metrics["index2item"]["exact"] / metrics["index2item"]["total"]
        logger.info(f"Epoch {epoch} - index2item: match={rate:.4f}")
        log_dict["eval/index2item_match"] = rate

    if wandb_log:
        import wandb

        wandb.log(log_dict)
