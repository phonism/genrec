"""Unified constrained decoding: dynamic CatalogTrie + shared LLMCodebookMixin.

Replaces the duplicated Trie implementations (``PrefixTrie`` and
``generation_trie.Trie``) and eliminates the copy-pasted LLM codebook / KV-cache
constrained beam search logic previously duplicated across ``LCRec`` and ``OneRec``.
"""
from __future__ import annotations

import glob
import logging
import os
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from torch.nn import functional as F

logger = logging.getLogger(__name__)


def resolve_codebook_tokens(tokenizer, num_codebooks: int, codebook_size: int):
    """Map each atomic SID token to its ID in the final vocabulary.

    A tokenizer may return the same UNK ID for all missing tokens. Such IDs
    must never be added to a catalog path or a decoding mask.
    """
    if num_codebooks < 1 or codebook_size < 1:
        raise ValueError("num_codebooks and codebook_size must be positive")
    reserved = {getattr(tokenizer, name, None)
                for name in ("unk_token_id", "eos_token_id", "pad_token_id")}
    vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else None
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)

    def valid(token_id):
        return (isinstance(token_id, int) and token_id >= 0 and token_id not in reserved
                and (vocab_size is None or token_id < vocab_size))

    mapping, seen = {}, set()
    for layer in range(num_codebooks):
        for code in range(codebook_size):
            token = f"<C{layer}_{code}>"
            token_id = convert(token) if callable(convert) else None
            if not valid(token_id):
                ids = tokenizer(token, add_special_tokens=False).input_ids
                if len(ids) != 1 or not valid(ids[0]):
                    continue
                token_id = ids[0]
            if token_id in seen:
                raise ValueError(f"duplicate codebook token ID {token_id} for {token}")
            mapping[layer, code] = token_id
            seen.add(token_id)
    return mapping


def generated_suffix(input_ids, prompt_len, marker, codebook_tokens):
    """Read only the generated suffix when the padded prompt width is known."""
    if prompt_len is not None:
        return input_ids[prompt_len:].tolist()
    tokens = input_ids.tolist()
    if marker:
        width = len(marker)
        for start in range(len(tokens) - width, -1, -1):
            if tokens[start : start + width] == marker:
                return tokens[start + width :]
    if not codebook_tokens:
        return tokens
    start = len(tokens)
    while start and tokens[start - 1] in codebook_tokens:
        start -= 1
    return tokens[start:]


class CatalogTrie:
    """Dynamic prefix tree constraining generation to valid catalog token sequences.

    Supports both:
    - Raw integer token sequences (TIGER / GRAM / arbitrary autoregressive IDs).
    - Codebook-mapped semantic IDs via ``CatalogTrie.from_semantic_ids(...)``.
    - Live industrial catalog updates via ``insert()`` and ``remove()`` without
      rebuilding the whole trie.
    - Prompt-agnostic decoding via ``prompt_len`` (O(1) slicing) as well as
      legacy ``response_marker_ids`` scanning for backwards compatibility.
    """

    def __init__(
        self,
        sequences: Optional[Iterable[Sequence[int]]] = None,
        eos_token_id: Optional[int] = None,
        append_eos: bool = False,
    ) -> None:
        self.eos_token_id = eos_token_id
        self.append_eos = append_eos
        self._edge_counts: Dict[Tuple[int, ...], Dict[int, int]] = defaultdict(dict)
        self._sequences: Dict[Tuple[int, ...], int] = defaultdict(int)
        self._size = 0

        # Optional metadata populated by ``from_semantic_ids``
        self.num_codebooks: Optional[int] = None
        self.codebook_size: Optional[int] = None
        self.tokenizer: Any = None
        self.token_id_map: Dict[Tuple[int, int], int] = {}
        self.all_codebook_tokens: Set[int] = set()
        self.response_marker_ids: List[int] = []

        if sequences is not None:
            for seq in sequences:
                self.insert(seq)

    def __len__(self) -> int:
        return self._size

    def insert(self, sequence: Sequence[int]) -> None:
        """Insert a token sequence into the trie (reference-counted for safe removal)."""
        tokens = tuple(int(tok) for tok in sequence)
        if not tokens:
            return
        if self.append_eos and self.eos_token_id is not None:
            tokens = tokens + (int(self.eos_token_id),)
        self._sequences[tokens] += 1
        self._size += 1
        for depth, tok in enumerate(tokens):
            prefix = tokens[:depth]
            children = self._edge_counts[prefix]
            children[tok] = children.get(tok, 0) + 1

    def remove(self, sequence: Sequence[int]) -> bool:
        """Remove one occurrence of a token sequence. Returns True if removed."""
        tokens = tuple(int(tok) for tok in sequence)
        if not tokens:
            return False
        if self.append_eos and self.eos_token_id is not None:
            tokens = tokens + (int(self.eos_token_id),)
        if self._sequences.get(tokens, 0) <= 0:
            return False

        self._sequences[tokens] -= 1
        if self._sequences[tokens] == 0:
            del self._sequences[tokens]
        self._size -= 1

        for depth, tok in enumerate(tokens):
            prefix = tokens[:depth]
            children = self._edge_counts.get(prefix)
            if children is None or tok not in children:
                continue
            children[tok] -= 1
            if children[tok] <= 0:
                del children[tok]
            if not children:
                del self._edge_counts[prefix]
        return True

    def allowed_next(self, prefix: Sequence[int], strict: bool = False) -> List[int]:
        """Return valid next token IDs given ``prefix``."""
        key = tuple(int(tok) for tok in prefix)
        children = self._edge_counts.get(key)
        if not children:
            if strict:
                raise ValueError(f"semantic-ID prefix is absent from catalog trie: {key}")
            return []
        return list(children.keys())

    def allowed_token_ids(self, generated_prefix: Sequence[int]) -> List[int]:
        """Strict lookup matching ``PrefixTrie.allowed_token_ids``."""
        return self.allowed_next(generated_prefix, strict=True)

    def sem_ids_to_token_ids(self, sem_ids: Sequence[int]) -> List[int]:
        """Map one semantic-ID tuple to position-specific codebook token IDs."""
        if self.num_codebooks is None:
            raise RuntimeError("sem_ids_to_token_ids requires a codebook-backed CatalogTrie")
        return [
            self.token_id_map[(codebook, int(code))]
            for codebook, code in enumerate(sem_ids)
            if codebook < self.num_codebooks
            and (codebook, int(code)) in self.token_id_map
        ]

    def insert_semantic_id(self, sem_ids: Sequence[int]) -> bool:
        """Dynamically insert a catalog item's semantic ID into the trie."""
        token_ids = self.sem_ids_to_token_ids(sem_ids)
        if len(sem_ids) != self.num_codebooks or len(token_ids) != self.num_codebooks:
            return False
        self.insert(token_ids)
        return True

    def remove_semantic_id(self, sem_ids: Sequence[int]) -> bool:
        """Dynamically remove one catalog item's semantic ID from the trie."""
        token_ids = self.sem_ids_to_token_ids(sem_ids)
        if len(sem_ids) != self.num_codebooks or len(token_ids) != self.num_codebooks:
            return False
        return self.remove(token_ids)

    def semantic_id_count(self, sem_ids: Sequence[int]) -> int:
        """Number of active items registered on one complete SID path."""
        tokens = self.sem_ids_to_token_ids(sem_ids)
        if len(sem_ids) != self.num_codebooks or len(tokens) != self.num_codebooks:
            return 0
        if self.append_eos and self.eos_token_id is not None:
            tokens.append(self.eos_token_id)
        return self._sequences.get(tuple(tokens), 0)

    @classmethod
    def from_semantic_ids(
        cls,
        sem_ids_list: Sequence[Sequence[int]],
        num_codebooks: int,
        codebook_size: int,
        tokenizer: Any,
        response_marker: str = "### Response:",
    ) -> "CatalogTrie":
        """Build a CatalogTrie from catalog semantic IDs and an LLM tokenizer."""
        trie = cls(eos_token_id=tokenizer.eos_token_id, append_eos=True)
        trie.num_codebooks = num_codebooks
        trie.codebook_size = codebook_size
        trie.tokenizer = tokenizer

        trie.token_id_map = resolve_codebook_tokens(tokenizer, num_codebooks, codebook_size)
        trie.all_codebook_tokens = set(trie.token_id_map.values())
        if response_marker:
            trie.response_marker_ids = list(
                tokenizer(response_marker, add_special_tokens=False).input_ids
            )

        skipped = 0
        for sem_ids in sem_ids_list:
            if not trie.insert_semantic_id(sem_ids):
                skipped += 1

        if skipped:
            logger.warning(
                "CatalogTrie: skipped %d/%d items whose semantic IDs have no codebook token",
                skipped,
                len(sem_ids_list),
            )
        if not trie.allowed_next((), strict=False) or skipped == len(sem_ids_list):
            raise ValueError("PrefixTrie contains no valid catalog semantic IDs")
        return trie

    def build_step_mask(
        self,
        prefixes: Sequence[Sequence[int]],
        vocab_size: int,
        device: torch.device,
        position_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Construct a boolean ``[len(prefixes), vocab_size]`` validity mask."""
        row_indices: List[int] = []
        token_indices: List[int] = []
        for row, prefix in enumerate(prefixes):
            allowed = self.allowed_token_ids(prefix)
            row_indices.extend([row] * len(allowed))
            token_indices.extend(allowed)
        mask = torch.zeros((len(prefixes), vocab_size), dtype=torch.bool, device=device)
        if row_indices:
            mask[
                torch.tensor(row_indices, device=device, dtype=torch.long),
                torch.tensor(token_indices, device=device, dtype=torch.long),
            ] = True
        if position_mask is not None:
            mask &= position_mask.unsqueeze(0)
        return mask

    def get_prefix_allowed_tokens_fn(
        self,
        prompt_len: Optional[int] = None,
    ) -> Callable[[int, torch.Tensor], List[int]]:
        """Return a HuggingFace ``generate(prefix_allowed_tokens_fn=...)`` callback.

        Passing ``prompt_len`` enables O(1) prompt-agnostic prefix slicing without
        scanning for any hard-coded English marker string.
        """
        fallback_eos = [int(self.eos_token_id)] if self.eos_token_id is not None else []

        def fn(batch_id: int, input_ids: torch.Tensor) -> List[int]:
            del batch_id
            generated = generated_suffix(
                input_ids, prompt_len, self.response_marker_ids, self.all_codebook_tokens
            )
            allowed = self.allowed_next(generated, strict=False)
            return allowed if allowed else fallback_eos

        return fn


class LLMCodebookMixin:
    """Shared LLM codebook management, safe checkpointing, and KV-cached beam search.

    Inherited by both ``LCRec`` and ``OneRec`` to keep a single source of truth
    for codebook token expansion, wrapper-prefix-safe ``save_pretrained``/load,
    and constrained beam decoding.
    """

    tokenizer: Any
    model: Any

    def _maybe_remap_wrapper_checkpoint(self, pretrained_path: str) -> None:
        """Repair checkpoints saved with an extra ``model.`` wrapper prefix."""
        if not os.path.isdir(pretrained_path):
            return
        sf_files = sorted(glob.glob(os.path.join(pretrained_path, "*.safetensors")))
        if not sf_files:
            return
        from safetensors import safe_open
        from safetensors.torch import load_file

        # Normal HF checkpoints were already loaded by from_pretrained.
        # Inspect shard headers before materializing any weights a second time.
        for path in sf_files:
            with safe_open(path, framework="pt", device="cpu") as shard:
                if any(key.startswith("model.model.") for key in shard.keys()):
                    break
        else:
            return

        sd: Dict[str, torch.Tensor] = {}
        for path in sf_files:
            sd.update(load_file(path))

        fixed = {
            key.replace("model.model.", "model.", 1).replace("model.lm_head.", "lm_head.", 1): val
            for key, val in sd.items()
        }
        missing, unexpected = self.model.load_state_dict(fixed, strict=False)
        missing = [k for k in missing if "lm_head" not in k]
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint remap failed for {pretrained_path}: "
                f"{len(missing)} missing (e.g. {missing[:3]}), "
                f"{len(unexpected)} unexpected (e.g. {unexpected[:3]})."
            )
        logger.info(
            "Remapped and loaded %d tensors from %d shard(s) in %s",
            len(fixed),
            len(sf_files),
            pretrained_path,
        )

    def gradient_checkpointing_enable(self, use_reentrant: bool = True) -> None:
        self._gc_use_reentrant = use_reentrant
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
        )

    def add_codebook_tokens(
        self,
        num_codebooks: int,
        codebook_size: int,
        mean_resizing: bool = False,
    ) -> int:
        """Add ``<C{i}_{j}>`` tokens in one batched call (O(N), not O(N^2))."""
        new_tokens = [
            f"<C{i}_{j}>" for i in range(num_codebooks) for j in range(codebook_size)
        ]
        num_added = int(
            self.tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
        )
        if num_added > 0:
            try:
                self.model.resize_token_embeddings(
                    len(self.tokenizer), mean_resizing=mean_resizing
                )
            except TypeError:
                self.model.resize_token_embeddings(len(self.tokenizer))
            self.model.config.vocab_size = len(self.tokenizer)
        return num_added

    def tokenize(self, prompt: str, *args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        return self.tokenizer(prompt, *args, **kwargs)

    def decode(self, ids: torch.Tensor, *args: Any, **kwargs: Any) -> str:
        return self.tokenizer.decode(ids, *args, **kwargs)

    def tokenize_sft_format(
        self,
        prompt: str,
        response: str = "",
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, Any]:
        prompt_ids = self.tokenizer(prompt).input_ids
        response_ids = self.tokenizer(response).input_ids
        input_ids = prompt_ids + response_ids + [self.tokenizer.eos_token_id]
        tensor = torch.LongTensor([input_ids]).to(device)
        return {
            "input_ids": tensor,
            "prompt_seq_length": len(prompt_ids),
            "attention_mask": torch.ones_like(tensor),
        }

    def save_pretrained(self, save_dir: str, **kwargs: Any) -> None:
        """Save inner HF model and tokenizer, normalizing any wrapper ``model.`` prefix."""
        if "state_dict" not in kwargs:
            kwargs["state_dict"] = self.model.state_dict()
        else:
            state_dict = kwargs["state_dict"]
            inner_keys = set(self.model.state_dict())
            stripped = {
                (key[6:] if key.startswith("model.") else key): value
                for key, value in state_dict.items()
            }
            if len(inner_keys.intersection(stripped)) > len(inner_keys.intersection(state_dict)):
                kwargs["state_dict"] = stripped
        is_main_process = kwargs.get("is_main_process", True)
        self.model.save_pretrained(save_dir, **kwargs)
        if is_main_process:
            self.tokenizer.save_pretrained(save_dir)

    def load_pretrained(self, load_dir: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(load_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            load_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self._maybe_remap_wrapper_checkpoint(load_dir)

    @torch.no_grad()
    def generate_constrained_beam(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_mask: torch.Tensor,
        code_map: torch.Tensor,
        num_codebooks: int,
        beam_width: int = 10,
        topk: int = 10,
        prefix_trie: Any = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Constrained beam search with KV cache reuse and optional CatalogTrie."""
        if beam_width < 1 or topk < 1 or num_codebooks < 1:
            raise ValueError("beam_width, topk and num_codebooks must be positive")
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        num_steps = num_codebooks + 1  # codebook tokens + EOS

        if position_mask.device != device:
            position_mask = position_mask.to(device)
        if code_map.device != device:
            code_map = code_map.to(device)

        # Prefill
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        logits = out.logits[:, -1, :]
        past_kv = out.past_key_values

        mask_0 = position_mask[0]
        if prefix_trie is not None:
            catalog_mask = torch.zeros_like(mask_0)
            allowed = torch.tensor(
                prefix_trie.allowed_token_ids(()), device=device, dtype=torch.long
            )
            catalog_mask[allowed] = True
            mask_0 = mask_0 & catalog_mask
        logits = logits.masked_fill(~mask_0.unsqueeze(0), float("-inf"))
        log_probs = F.log_softmax(logits, dim=-1)

        # A catalog may have fewer prefixes than beams. Use a real prefix for
        # inactive cache slots while keeping their scores at negative infinity.
        beam_scores, topk_ids = log_probs.topk(min(beam_width, log_probs.size(-1)), dim=-1)
        if topk_ids.size(1) < beam_width:
            missing = beam_width - topk_ids.size(1)
            beam_scores = F.pad(beam_scores, (0, missing), value=float("-inf"))
            topk_ids = F.pad(topk_ids, (0, missing))
        topk_ids = torch.where(torch.isfinite(beam_scores), topk_ids, topk_ids[:, :1])
        beam_tokens = topk_ids.unsqueeze(-1)
        past_kv = self._expand_past_kv(past_kv, beam_width)
        attn_mask = (
            attention_mask.unsqueeze(1)
            .expand(-1, beam_width, -1)
            .reshape(batch_size * beam_width, seq_len)
        )

        # Autoregressive decoding steps 1..num_steps-1
        for step in range(1, num_steps):
            next_input = beam_tokens[:, :, -1].reshape(batch_size * beam_width, 1)
            attn_mask = torch.cat(
                [
                    attn_mask,
                    torch.ones(
                        batch_size * beam_width, 1, device=device, dtype=attn_mask.dtype
                    ),
                ],
                dim=-1,
            )
            out = self.model(
                input_ids=next_input,
                attention_mask=attn_mask,
                past_key_values=past_kv,
                use_cache=True,
            )
            logits = out.logits[:, -1, :]
            past_kv = out.past_key_values

            if prefix_trie is None:
                mask_s = position_mask[step].unsqueeze(0)
            else:
                prefixes = beam_tokens.reshape(batch_size * beam_width, -1).detach().cpu().tolist()
                if hasattr(prefix_trie, "build_step_mask"):
                    mask_s = prefix_trie.build_step_mask(
                        prefixes, logits.shape[-1], device, position_mask=position_mask[step]
                    )
                else:
                    row_idx, tok_idx = [], []
                    for row, prefix in enumerate(prefixes):
                        allowed = prefix_trie.allowed_token_ids(prefix)
                        row_idx.extend([row] * len(allowed))
                        tok_idx.extend(allowed)
                    mask_s = torch.zeros_like(logits, dtype=torch.bool)
                    mask_s[
                        torch.tensor(row_idx, device=device, dtype=torch.long),
                        torch.tensor(tok_idx, device=device, dtype=torch.long),
                    ] = True
                    mask_s &= position_mask[step].unsqueeze(0)

            logits = logits.masked_fill(~mask_s, float("-inf"))
            log_probs = F.log_softmax(logits, dim=-1).view(batch_size, beam_width, -1)

            if step < num_codebooks:
                candidate_scores = (beam_scores.unsqueeze(-1) + log_probs).view(batch_size, -1)
                top_scores, top_indices = candidate_scores.topk(beam_width, dim=-1)
                top_indices = torch.where(torch.isfinite(top_scores), top_indices, top_indices[:, :1])
                vocab_size = log_probs.size(-1)
                beam_idx = top_indices // vocab_size
                token_idx = top_indices % vocab_size

                beam_scores = top_scores
                prev_tokens = torch.gather(
                    beam_tokens,
                    1,
                    beam_idx.unsqueeze(-1).expand(-1, -1, beam_tokens.size(-1)),
                )
                beam_tokens = torch.cat([prev_tokens, token_idx.unsqueeze(-1)], dim=-1)

                reorder_idx = (
                    torch.arange(batch_size, device=device).unsqueeze(1) * beam_width + beam_idx
                ).view(-1)
                past_kv = self._reorder_past_kv(past_kv, reorder_idx)
                attn_mask = attn_mask[reorder_idx]
            else:
                eos_token_idx = position_mask[step].nonzero(as_tuple=False)[0, 0]
                beam_scores = beam_scores + log_probs[:, :, eos_token_idx]

        sem_ids = torch.zeros(batch_size, beam_width, num_codebooks, dtype=torch.long, device=device)
        for c in range(num_codebooks):
            sem_ids[:, :, c] = code_map[c][beam_tokens[:, :, c]]

        sorted_idx = beam_scores.argsort(dim=-1, descending=True)[:, :topk]
        sem_ids = torch.gather(
            sem_ids, 1, sorted_idx.unsqueeze(-1).expand(-1, -1, num_codebooks)
        )
        scores = torch.gather(beam_scores, 1, sorted_idx)
        return sem_ids, scores

    @staticmethod
    def _expand_past_kv(past_kv: Any, beam_width: int) -> Any:
        from transformers import DynamicCache

        if isinstance(past_kv, DynamicCache):
            new_cache = DynamicCache()
            if hasattr(past_kv, "layers"):
                for layer_idx in range(len(past_kv)):
                    layer = past_kv.layers[layer_idx]
                    key, value = layer.keys, layer.values
                    new_key = (
                        key.unsqueeze(1).expand(-1, beam_width, -1, -1, -1).reshape(-1, *key.shape[1:])
                    )
                    new_value = (
                        value.unsqueeze(1).expand(-1, beam_width, -1, -1, -1).reshape(-1, *value.shape[1:])
                    )
                    new_cache.update(new_key, new_value, layer_idx)
            else:
                for layer_idx, (key, value) in enumerate(zip(past_kv.key_cache, past_kv.value_cache)):
                    new_key = (
                        key.unsqueeze(1).expand(-1, beam_width, -1, -1, -1).reshape(-1, *key.shape[1:])
                    )
                    new_value = (
                        value.unsqueeze(1).expand(-1, beam_width, -1, -1, -1).reshape(-1, *value.shape[1:])
                    )
                    new_cache.update(new_key, new_value, layer_idx)
            return new_cache

        return tuple(
            tuple(
                t.unsqueeze(1)
                .expand(-1, beam_width, -1, -1, -1)
                .reshape(t.size(0) * beam_width, *t.shape[1:])
                for t in layer_kv
            )
            for layer_kv in past_kv
        )

    @staticmethod
    def _reorder_past_kv(past_kv: Any, reorder_idx: torch.Tensor) -> Any:
        from transformers import DynamicCache

        if isinstance(past_kv, DynamicCache):
            past_kv.reorder_cache(reorder_idx)
            return past_kv
        return tuple(
            tuple(t.index_select(0, reorder_idx) for t in layer_kv)
            for layer_kv in past_kv
        )

    @torch.no_grad()
    def generate_topk(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 3,
        beam_width: int = 10,
        topk: Optional[int] = None,
        allowed_token_fn: Optional[Callable[[int], bool]] = None,
        eos_token_id: Optional[int] = None,
        temperature: float = 1.0,
    ) -> List[List[Tuple[torch.Tensor, float]]]:
        """Simple generic beam search fallback for unconstrained or custom token filters."""
        batch_size = input_ids.size(0)
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        topk = topk or beam_width
        eos_token_id = eos_token_id if eos_token_id is not None else self.tokenizer.eos_token_id

        beams = [[(input_ids[i], 0.0, False)] for i in range(batch_size)]
        for _ in range(max_new_tokens):
            new_beams = []
            for b in range(batch_size):
                candidates = []
                for seq, score, finished in beams[b]:
                    if finished:
                        candidates.append((seq, score, True))
                        continue
                    attn = torch.ones(1, seq.size(0), device=device, dtype=attention_mask.dtype)
                    out = self.model(input_ids=seq.unsqueeze(0), attention_mask=attn)
                    log_probs = F.log_softmax(out.logits[0, -1] / temperature, dim=-1)
                    next_scores, next_tokens = torch.topk(log_probs, beam_width)
                    for tok, tok_logp in zip(next_tokens.tolist(), next_scores.tolist()):
                        if allowed_token_fn and not allowed_token_fn(tok):
                            continue
                        new_seq = torch.cat([seq, torch.tensor([tok], device=device)])
                        candidates.append((new_seq, score + tok_logp, tok == eos_token_id))
                if not candidates:
                    candidates = beams[b]
                candidates.sort(key=lambda item: item[1], reverse=True)
                new_beams.append(candidates[:beam_width])
            beams = new_beams
            if all(all(fin for _, _, fin in beam) for beam in beams):
                break

        return [
            [(seq, score) for seq, score, _ in sorted(beam, key=lambda x: x[1], reverse=True)[:topk]]
            for beam in beams
        ]
