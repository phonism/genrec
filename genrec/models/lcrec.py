"""
LCRec: Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation
https://arxiv.org/pdf/2311.09049
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from genrec.core.decoding import LLMCodebookMixin


class LCRec(LLMCodebookMixin, nn.Module):
    """LC-Rec implementation based on an autoregressive LLM backbone.

    Inherits codebook token management, safe checkpoint serialization, and
    KV-cached constrained beam search from :class:`LLMCodebookMixin`.
    """

    def __init__(self, pretrained_path: str) -> None:
        super().__init__()
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(pretrained_path)
        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(pretrained_path)
        self._maybe_remap_wrapper_checkpoint(pretrained_path)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **generate_kwargs,
    ) -> Dict[str, torch.Tensor]:
        del generate_kwargs
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
