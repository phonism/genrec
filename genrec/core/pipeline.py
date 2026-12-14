"""Industrial inference & live-catalog serving facade for generative recommenders.

Combines four orthogonal components into a single deployable pipeline:
    ItemTokenizer + Generative Model + Dynamic CatalogTrie + SemanticIdItemMapper

Supports live item onboarding (``register_item``) and delisting (``remove_item``)
without retraining the generative backbone.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import torch

from genrec.core.decoding import CatalogTrie
from genrec.core.tokenizer import ItemTokenizer
from genrec.modules.metrics import SemanticIdItemMapper


@dataclass(frozen=True)
class RecommendationResult:
    """Deployable item-level top-K recommendations and log-probability scores."""

    item_ids: torch.Tensor   # [B, topk]
    scores: torch.Tensor     # [B, topk]
    semantic_ids: torch.Tensor  # [B, beam_width, num_codebooks]


class GenerativeRecPipeline:
    """End-to-end serving pipeline for semantic-ID generative recommenders."""

    def __init__(
        self,
        model: Any,
        tokenizer: ItemTokenizer,
        trie: CatalogTrie,
        item_mapper: SemanticIdItemMapper,
        position_mask: torch.Tensor,
        code_map: torch.Tensor,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.trie = trie
        self.item_mapper = item_mapper
        self.position_mask = position_mask
        self.code_map = code_map
        if (trie.num_codebooks != tokenizer.num_layers or len(trie) != item_mapper.num_items
                or any(trie.semantic_id_count(sid) != count for sid, count in item_mapper.bucket_sizes())):
            raise ValueError("catalog trie and item mapper must contain the same items and SID counts")

    @torch.no_grad()
    def recommend(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        topk: int = 10,
        beam_width: Optional[int] = None,
    ) -> RecommendationResult:
        """Generate catalog-constrained top-K deployable item IDs."""
        if topk < 1 or (beam_width is not None and beam_width < 1):
            raise ValueError("topk and beam_width must be positive")
        width = max(topk, beam_width or topk)
        if self.item_mapper.num_items == 0:
            batch = input_ids.shape[0]
            return RecommendationResult(
                item_ids=input_ids.new_full((batch, topk), self.item_mapper.padding_item_id),
                scores=torch.full((batch, topk), float("-inf"), device=input_ids.device),
                semantic_ids=input_ids.new_full((batch, width, self.tokenizer.num_layers), -1),
            )
        sem_ids, beam_scores = self.model.generate_constrained_beam(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_mask=self.position_mask,
            code_map=self.code_map,
            num_codebooks=self.tokenizer.num_layers,
            beam_width=width,
            topk=width,
            prefix_trie=self.trie,
        )
        if beam_scores.shape != sem_ids.shape[:2]:
            raise ValueError("beam scores must be aligned with generated semantic IDs")
        valid_ids = sem_ids.masked_fill(~torch.isfinite(beam_scores).unsqueeze(-1), -1)
        item_ids, indices = self.item_mapper.map_predictions(valid_ids, topk=topk, return_indices=True)
        scores = beam_scores.gather(1, indices.clamp_min(0)).masked_fill(indices < 0, float("-inf"))
        return RecommendationResult(item_ids=item_ids, scores=scores, semantic_ids=sem_ids)

    def register_item(
        self,
        item_id: int,
        embedding: np.ndarray,
        popularity: int = 0,
    ) -> Tuple[int, ...]:
        """Add or replace one item without disturbing other members of its bucket."""
        item_id, popularity = int(item_id), int(popularity)
        if item_id == self.item_mapper.padding_item_id or popularity < 0:
            raise ValueError("invalid item ID or popularity")
        encoded = np.asarray(self.tokenizer.encode(np.asarray(embedding, dtype=np.float32)))
        if encoded.shape != (1, self.tokenizer.num_layers) or not np.issubdtype(encoded.dtype, np.integer):
            raise ValueError("expected exactly one integer semantic ID")
        sid = tuple(int(code) for code in encoded[0])
        old = self.item_mapper.semantic_id(item_id)
        if old != sid:
            # Validate the new path before removing the original registration.
            if not self.trie.insert_semantic_id(sid):
                raise ValueError(f"invalid catalog semantic ID {sid}")
            if old is not None and not self.trie.remove_semantic_id(old):
                self.trie.remove_semantic_id(sid)
                raise RuntimeError(f"catalog trie missing previous semantic ID {old}")
        self.item_mapper.register_item(item_id, sid, popularity)
        return sid

    def remove_item(self, item_id: int) -> bool:
        """Remove exactly one reference, promoting a remaining item on collisions."""
        sid = self.item_mapper.semantic_id(item_id)
        if sid is None:
            return False
        if not self.trie.remove_semantic_id(sid):
            raise RuntimeError(f"catalog trie missing semantic ID {sid}")
        return self.item_mapper.remove_item(item_id)
