"""
OneRec: Generative Recommender with RQ-KMeans/RQ-VAE + SFT + GRPO pipeline.

Wraps an autoregressive LLM backbone with codebook tokens, KV-cached constrained
beam decoding (via :class:`LLMCodebookMixin`), and GRPO rollout/log-prob methods.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from genrec.core.decoding import LLMCodebookMixin


class OneRec(LLMCodebookMixin, nn.Module):
    """OneRec model based on a causal LLM backbone (SFT, CLM, and GRPO)."""

    def __init__(self, pretrained_path: str, torch_dtype: str = "auto") -> None:
        super().__init__()
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(pretrained_path)
        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            pretrained_path,
            torch_dtype=torch_dtype,
        )
        self._maybe_remap_wrapper_checkpoint(pretrained_path)

    def add_item_sep_token(self) -> int:
        """Add ``<|item_sep|>`` special token for CLM format and return its ID."""
        num_added = self.tokenizer.add_special_tokens(
            {"additional_special_tokens": ["<|item_sep|>"]}
        )
        if num_added > 0:
            self.model.resize_token_embeddings(len(self.tokenizer))
            self.model.config.vocab_size = len(self.tokenizer)
        self.item_sep_token_id = self.tokenizer.convert_tokens_to_ids("<|item_sep|>")
        return self.item_sep_token_id

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        prompt_len: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        del kwargs
        # Dispatches gradient-bearing GRPO forward through DDP/FSDP wrapper.
        if prompt_len is not None:
            return self.compute_log_probs(input_ids, prompt_len, attention_mask)
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    @torch.no_grad()
    def generate_for_grpo(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_generations: int = 16,
        max_new_tokens: int = 4,
        temperature: float = 1.0,
        prefix_allowed_tokens_fn: Optional[Callable] = None,
        use_beam_search: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate ``num_generations`` completions per prompt and their log-probs for GRPO."""
        B, L = input_ids.shape
        device = input_ids.device

        if use_beam_search:
            gen_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                num_beams=num_generations,
                num_return_sequences=num_generations,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        else:
            expanded_ids = input_ids.repeat_interleave(num_generations, dim=0)
            expanded_mask = attention_mask.repeat_interleave(num_generations, dim=0)
            gen_kwargs = dict(
                input_ids=expanded_ids,
                attention_mask=expanded_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_k=0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        if prefix_allowed_tokens_fn is not None:
            gen_kwargs["prefix_allowed_tokens_fn"] = prefix_allowed_tokens_fn

        gc_was_enabled = getattr(self.model, "is_gradient_checkpointing", False)
        prev_use_cache = self.model.config.use_cache
        if gc_was_enabled:
            self.model.gradient_checkpointing_disable()
        self.model.config.use_cache = True
        try:
            generated_ids = self.model.generate(**gen_kwargs)
        finally:
            self.model.config.use_cache = prev_use_cache
            if gc_was_enabled:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={
                        "use_reentrant": getattr(self, "_gc_use_reentrant", True)
                    }
                )

        target_len = L + max_new_tokens
        if generated_ids.size(1) < target_len:
            pad = torch.full(
                (generated_ids.size(0), target_len - generated_ids.size(1)),
                self.tokenizer.pad_token_id,
                device=device,
                dtype=generated_ids.dtype,
            )
            generated_ids = torch.cat([generated_ids, pad], dim=1)
        elif generated_ids.size(1) > target_len:
            generated_ids = generated_ids[:, :target_len]

        gen_log_probs = self.compute_log_probs(generated_ids, prompt_len=L)
        return generated_ids, gen_log_probs

    def compute_log_probs(
        self,
        input_ids: torch.Tensor,
        prompt_len: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute per-token log probabilities for the generated suffix."""
        if attention_mask is None:
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        shift_logits = logits[:, prompt_len - 1 : -1, :]
        shift_labels = input_ids[:, prompt_len:]

        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
        pad_mask = (shift_labels != self.tokenizer.pad_token_id).float()
        return token_log_probs * pad_mask
