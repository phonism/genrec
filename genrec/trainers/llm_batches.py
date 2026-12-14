"""Picklable collation functions for LCRec and OneRec loaders."""

import torch


def _encode_prompts(tokenizer, prompts, max_length, *, truncate_left=False):
    """Use left padding for generation without changing the tokenizer for other tasks."""
    padding = tokenizer.padding_side
    if truncate_left:
        truncation = tokenizer.truncation_side
    try:
        tokenizer.padding_side = "left"
        if truncate_left:
            # GRPO needs the trailing response marker to constrain each rollout.
            tokenizer.truncation_side = "left"
        return tokenizer(
            prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
    finally:
        tokenizer.padding_side = padding
        if truncate_left:
            tokenizer.truncation_side = truncation


def lcrec_collate_fn(batch, tokenizer, max_length=512, num_codebooks=5, is_eval=False):
    """Collate function for LCRec dataset."""
    prompts = [s["prompt"] for s in batch]
    responses = [s["response"] for s in batch]
    tasks = [s["task"] for s in batch]

    if is_eval:
        encoded = _encode_prompts(tokenizer, prompts, max_length)
        labels = None
    else:
        full_texts = [p + r + tokenizer.eos_token for p, r in zip(prompts, responses)]
        encoded = tokenizer(
            full_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        labels = encoded["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100
        prompt_enc = tokenizer(prompts, add_special_tokens=False)
        for i, pids in enumerate(prompt_enc.input_ids):
            labels[i, : len(pids)] = -100

    default_sem_ids = [0] * num_codebooks
    target_sem_ids, target_items = [], []
    for s in batch:
        if s["task"] in ["seqrec", "item2index"]:
            target_sem_ids.append(s.get("target_sem_ids", default_sem_ids))
            target_items.append(s.get("target_item", -1))
        else:
            target_sem_ids.append(default_sem_ids)
            target_items.append(-1)

    result = {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "tasks": tasks,
        "target_sem_ids": torch.tensor(target_sem_ids, dtype=torch.long),
        "target_items": torch.tensor(target_items, dtype=torch.long),
    }
    if labels is not None:
        result["labels"] = labels
    elif "index2item" in tasks:
        # Evaluation encodes only the prompt. Retain the reference text outside
        # the model inputs for the optional free-text match metric.
        result["responses"] = responses
    return result


def onerec_collate_fn(batch, tokenizer, max_length=512, num_codebooks=3, is_eval=False):
    """Collate function for OneRec SFT dataset."""
    mapped_batch = []
    for s in batch:
        mapped = dict(s)
        task = s["task"]
        if task == "sidsft":
            mapped["task"] = "seqrec"
        elif task == "title2sid":
            mapped["task"] = "item2index"
        elif task == "sid2title":
            mapped["task"] = "index2item"
        mapped_batch.append(mapped)

    result = lcrec_collate_fn(mapped_batch, tokenizer, max_length, num_codebooks, is_eval)
    result["original_tasks"] = [s["task"] for s in batch]
    return result


def rl_collate_fn(batch, tokenizer, max_length=512, num_codebooks=3):
    """Collate function for RL dataset (prompt-only, left padding for generation)."""
    prompts = [s["prompt"] for s in batch]

    encoded = _encode_prompts(tokenizer, prompts, max_length, truncate_left=True)

    default_sem_ids = [0] * num_codebooks
    target_sem_ids = [s.get("target_sem_ids", default_sem_ids) for s in batch]
    target_items = [s.get("target_item", -1) for s in batch]

    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "target_sem_ids": torch.tensor(target_sem_ids, dtype=torch.long),
        "target_items": torch.tensor(target_items, dtype=torch.long),
        "tasks": [s.get("task", "sidsft") for s in batch],
    }
