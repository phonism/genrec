"""Catalog-prefix constraints for semantic-ID generation.

Backed by the unified :class:`genrec.core.decoding.CatalogTrie`.
"""
from __future__ import annotations

from typing import Dict, List, Set

from genrec.core.decoding import CatalogTrie


class PrefixTrie(CatalogTrie):
    """Backwards-compatible semantic-ID ``CatalogTrie`` facade."""

    def __init__(
        self,
        sem_ids_list: List[List[int]],
        num_codebooks: int,
        codebook_size: int,
        tokenizer,
        response_marker: str = "### Response:",
    ) -> None:
        built = CatalogTrie.from_semantic_ids(
            sem_ids_list=sem_ids_list,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            tokenizer=tokenizer,
            response_marker=response_marker,
        )
        self.__dict__.update(built.__dict__)

    @property
    def trie(self) -> Dict[tuple, Set[int]]:
        """Legacy read-only view mapping prefix tuples to allowed token sets."""
        return {prefix: set(children.keys()) for prefix, children in self._edge_counts.items()}
