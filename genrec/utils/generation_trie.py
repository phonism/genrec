"""Trie data structure for constrained beam search in generative retrieval.

Used by GRAM to constrain decoding to valid item lexical IDs.
Delegates storage and prefix lookups to the unified :class:`CatalogTrie`.
Reference: GRAM (ACL 2025).
"""
from __future__ import annotations

from typing import Dict, List, Optional

from genrec.core.decoding import CatalogTrie


class Trie:
    """Prefix tree for constrained beam search backed by ``CatalogTrie``."""

    def __init__(self, sequences: Optional[List[List[int]]] = None):
        self._catalog = CatalogTrie(sequences=sequences or [])
        self.append_trie: Optional["Trie"] = None
        self.bos_token_id: Optional[int] = None

    @property
    def len(self) -> int:
        return len(self._catalog)

    @property
    def trie_dict(self) -> Dict:
        root: Dict = {}
        for seq in self._catalog._sequences:
            node = root
            for tok in seq:
                node = node.setdefault(tok, {})
        return root

    @trie_dict.setter
    def trie_dict(self, value: Dict) -> None:
        self._catalog = CatalogTrie()

        def _populate(prefix: List[int], node: Dict) -> None:
            if not node:
                if prefix:
                    self._catalog.insert(prefix)
                return
            for tok, child in node.items():
                _populate(prefix + [int(tok)], child)

        _populate([], value)

    def append(self, trie: "Trie", bos_token_id: int) -> None:
        self.append_trie = trie
        self.bos_token_id = bos_token_id

    def add(self, sequence: List[int]) -> None:
        self._catalog.insert(sequence)

    def get(self, prefix_sequence: List[int]) -> List[int]:
        if len(prefix_sequence) == 0:
            output = self._catalog.allowed_next((), strict=False)
            if self.append_trie is not None and self.bos_token_id in output:
                output.remove(self.bos_token_id)
                output += self.append_trie.get([])
            return output

        direct = self._catalog.allowed_next(prefix_sequence, strict=False)
        if direct:
            return direct
        if self.append_trie is not None:
            return self.append_trie.get(prefix_sequence)
        return []

    @staticmethod
    def load_from_dict(trie_dict: Dict) -> "Trie":
        trie = Trie()
        trie.trie_dict = trie_dict
        return trie

    def __iter__(self):
        return (list(seq) for seq in self._catalog._sequences)

    def __len__(self) -> int:
        return len(self._catalog)

    def __getitem__(self, value: List[int]) -> List[int]:
        return self.get(value)


def prefix_allowed_tokens_fn(candidate_trie: Trie):
    """Create a ``prefix_allowed_tokens_fn`` for HuggingFace ``generate()``."""
    def prefix_allowed_tokens(batch_id, sentence):
        del batch_id
        return candidate_trie.get(sentence.tolist())

    return prefix_allowed_tokens
