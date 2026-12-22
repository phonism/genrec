"""Pluggable item semantic-ID tokenizer interface and implementations.

Decouples item tokenization (RQ-KMeans, RQ-VAE, OPQ, custom) from datasets
and downstream models. Every tokenizer exposes the same minimal lifecycle:
``fit -> encode -> decode -> save / load -> health_report -> build_item_mapper``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Type

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class CodebookHealth:
    """Standardized codebook utilization & collision diagnostics."""

    num_items: int
    num_layers: int
    codebook_size: int
    unique_sids: int
    collision_rate: float
    max_collision_group: int
    per_layer_usage: List[float]
    per_layer_max_freq: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_codebook_health(sem_ids: Any, codebook_size: int) -> CodebookHealth:
    """Compute uniform health stats for any ``[N, L]`` semantic-ID array."""
    import numpy as np

    arr = np.asarray(sem_ids, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("sem_ids must be a non-empty 2-D array of shape [num_items, num_layers]")
    if codebook_size <= 0:
        raise ValueError("codebook_size must be positive")

    num_items, num_layers = arr.shape
    tuples = [tuple(row.tolist()) for row in arr]
    counts = Counter(tuples)
    unique_sids = len(counts)
    max_group = max(counts.values())

    layer_usage: List[float] = []
    layer_max_freq: List[float] = []
    for layer in range(num_layers):
        col_counts = Counter(arr[:, layer].tolist())
        layer_usage.append(len(col_counts) / float(codebook_size))
        layer_max_freq.append(max(col_counts.values()) / float(num_items))

    return CodebookHealth(
        num_items=num_items,
        num_layers=num_layers,
        codebook_size=codebook_size,
        unique_sids=unique_sids,
        collision_rate=1.0 - unique_sids / float(num_items),
        max_collision_group=max_group,
        per_layer_usage=layer_usage,
        per_layer_max_freq=layer_max_freq,
    )


def append_disambiguation_code(
    sem_ids: Any,
    codebook_size: int,
) -> Tuple[Any, Dict[str, int]]:
    """Append a deterministic within-bucket suffix so every item SID is unique."""
    import numpy as np

    arr = np.asarray(sem_ids, dtype=np.int64)
    if arr.ndim == 1 and not arr.size:
        arr = arr.reshape(0, 0)
    if arr.ndim != 2:
        raise ValueError("sem_ids must have shape [num_items, num_layers]")
    if codebook_size < 1:
        raise ValueError("codebook_size must be positive")

    # The pre-increment count is the item's ordinal in catalog order.
    counts = Counter()
    suffixes = np.empty((len(arr), 1), dtype=np.int64)
    for index, row in enumerate(arr.tolist()):
        key = tuple(row)
        suffixes[index, 0] = counts[key]
        counts[key] += 1
    max_group = max(counts.values(), default=0)
    if max_group > codebook_size:
        raise ValueError(
            "collision suffix exceeds codebook token range: "
            f"max_group={max_group}, codebook_size={codebook_size}"
        )
    stats = {
        "raw_unique": len(counts),
        "collision_groups": sum(n > 1 for n in counts.values()),
        "collision_items": sum(n for n in counts.values() if n > 1),
        "max_group": max_group,
    }
    return np.concatenate([arr, suffixes], axis=1), stats


class ItemTokenizer(ABC):
    """Unified interface for item semantic-ID tokenizers."""

    num_layers: int
    codebook_size: int

    @abstractmethod
    def fit(self, embeddings: np.ndarray, **kwargs: Any) -> "ItemTokenizer":
        """Fit tokenizer parameters on item embeddings ``[N, D]``."""

    @abstractmethod
    def encode(self, embeddings: np.ndarray) -> np.ndarray:
        """Encode item embeddings ``[N, D]`` into integer SIDs ``[N, num_layers]``."""

    def decode(self, sem_ids: np.ndarray) -> np.ndarray:
        """Reconstruct approximate item embeddings from ``[N, num_layers]`` SIDs."""
        raise NotImplementedError(f"{type(self).__name__} does not implement decode()")

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist tokenizer state to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "ItemTokenizer":
        """Restore tokenizer state from disk."""

    def health_report(self, sem_ids: np.ndarray) -> CodebookHealth:
        return compute_codebook_health(sem_ids, codebook_size=self.codebook_size)

    def build_item_mapper(
        self,
        sem_ids: Sequence[Sequence[int]],
        train_sequences: Sequence[Sequence[int]],
        train_holdout: int = 0,
        padding_item_id: int = -1,
    ):
        """Create a leakage-free training-only ``SemanticIdItemMapper``."""
        from genrec.modules.metrics import SemanticIdItemMapper

        return SemanticIdItemMapper.from_sequences(
            semantic_ids=sem_ids,
            sequences=train_sequences,
            train_holdout=train_holdout,
            padding_item_id=padding_item_id,
        )


def _torch_kmeans_layer(
    data: np.ndarray,
    k: int,
    max_iter: int = 100,
    seed: int = 42,
    dead_reinit: bool = True,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast PyTorch k-means++ + Lloyd iterations (CPU or CUDA) with dead-cluster reinit."""
    import numpy as np
    import torch

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    x = torch.as_tensor(data, dtype=torch.float32, device=dev)
    n, d = x.shape
    if k < 1:
        raise ValueError(f"codebook_size ({k}) must be positive")
    if k > n:
        raise ValueError(f"codebook_size ({k}) cannot exceed number of items ({n})")

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # k-means++ seeding
    centroids = torch.empty((k, d), dtype=torch.float32, device=dev)
    first = int(torch.randint(0, n, (1,), generator=gen, device=dev).item())
    centroids[0] = x[first]
    min_dist_sq = ((x - centroids[0]).square()).sum(dim=1)
    for c in range(1, k):
        probs = min_dist_sq.clamp(min=0.0)
        total = probs.sum()
        if float(total.item()) <= 0.0:
            idx = int(torch.randint(0, n, (1,), generator=gen, device=dev).item())
        else:
            idx = int(torch.multinomial(probs / total, 1, generator=gen).item())
        centroids[c] = x[idx]
        dist_sq = ((x - centroids[c]).square()).sum(dim=1)
        min_dist_sq = torch.minimum(min_dist_sq, dist_sq)

    x_sq = x.square().sum(dim=1, keepdim=True)
    codes: Optional[torch.Tensor] = None
    for _ in range(max_iter):
        c_sq = centroids.square().sum(dim=1).unsqueeze(0)
        dists = (x_sq + c_sq - 2.0 * (x @ centroids.T)).clamp(min=0.0)
        new_codes = dists.argmin(dim=1)
        if codes is not None and torch.equal(new_codes, codes):
            break
        codes = new_codes

        counts = torch.bincount(codes, minlength=k)
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, codes, x)
        alive = counts > 0
        centroids[alive] = sums[alive] / counts[alive].unsqueeze(1).to(centroids.dtype)

        if dead_reinit and not bool(alive.all().item()):
            dead_ids = (~alive).nonzero(as_tuple=False).squeeze(-1)
            err = (x - centroids[codes]).square().sum(dim=1)
            farthest = torch.argsort(err, descending=True)
            for idx_pos, cid in enumerate(dead_ids.tolist()):
                centroids[cid] = x[farthest[idx_pos % n]]

    # Final assignment after last update
    c_sq = centroids.square().sum(dim=1).unsqueeze(0)
    codes = (x_sq + c_sq - 2.0 * (x @ centroids.T)).argmin(dim=1)
    return centroids.cpu().numpy(), codes.cpu().numpy().astype(np.int64)


class RqKmeansTokenizer(ItemTokenizer):
    """Residual Quantized K-Means tokenizer supporting sklearn and fast PyTorch backends."""

    def __init__(
        self,
        num_layers: int = 3,
        codebook_size: int = 256,
        backend: str = "torch",
        max_iter: int = 100,
        n_init: int = 3,
        batch_size: int = 4096,
        dead_reinit: bool = True,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        if backend not in {"torch", "auto", "full", "minibatch"}:
            raise ValueError(f"unsupported RqKmeansTokenizer backend: {backend!r}")
        if num_layers < 1 or codebook_size < 1:
            raise ValueError("num_layers and codebook_size must be positive")
        self.num_layers = num_layers
        self.codebook_size = codebook_size
        self.backend = backend
        self.max_iter = max_iter
        self.n_init = n_init
        self.batch_size = batch_size
        self.dead_reinit = dead_reinit
        self.seed = seed
        self.device = device
        self.centroids: List[np.ndarray] = []

    def fit(self, embeddings: np.ndarray, **kwargs: Any) -> "RqKmeansTokenizer":
        import numpy as np

        del kwargs
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("embeddings must have shape [num_items, dim]")

        if self.backend == "torch":
            self.centroids = []
            residual = arr.copy()
            for layer in range(self.num_layers):
                centroids, codes = _torch_kmeans_layer(
                    residual,
                    k=self.codebook_size,
                    max_iter=self.max_iter,
                    seed=self.seed + layer,
                    dead_reinit=self.dead_reinit,
                    device=self.device,
                )
                self.centroids.append(centroids)
                residual = residual - centroids[codes]
            return self

        from genrec.models.rqkmeans import RqKmeans

        rq = RqKmeans(
            n_layers=self.num_layers,
            codebook_size=self.codebook_size,
            random_state=self.seed,
            max_iter=self.max_iter,
            batch_size=self.batch_size,
            backend=self.backend,
            n_init=self.n_init,
            dead_reinit=self.dead_reinit,
        )
        rq.fit(arr)
        self.centroids = [c.astype(np.float32, copy=True) for c in rq.centroids]
        return self

    def encode(self, embeddings: np.ndarray) -> np.ndarray:
        import numpy as np

        if len(self.centroids) != self.num_layers:
            raise RuntimeError("RqKmeansTokenizer must be fitted or loaded before encode()")
        residual = np.asarray(embeddings, dtype=np.float32).copy()
        if residual.ndim == 1:
            residual = residual[None, :]
        n = residual.shape[0]
        sem_ids = np.zeros((n, self.num_layers), dtype=np.int64)
        for layer, centroids in enumerate(self.centroids):
            x_sq = (residual ** 2).sum(axis=1, keepdims=True)
            c_sq = (centroids ** 2).sum(axis=1, keepdims=True).T
            dists = x_sq + c_sq - 2.0 * (residual @ centroids.T)
            codes = dists.argmin(axis=1)
            sem_ids[:, layer] = codes
            residual = residual - centroids[codes]
        return sem_ids

    def decode(self, sem_ids: np.ndarray) -> np.ndarray:
        import numpy as np

        if len(self.centroids) != self.num_layers:
            raise RuntimeError("RqKmeansTokenizer must be fitted or loaded before decode()")
        arr = np.asarray(sem_ids, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != self.num_layers:
            raise ValueError(f"expected {self.num_layers} layers, got {arr.shape[1]}")
        reconstructed = np.zeros((arr.shape[0], self.centroids[0].shape[1]), dtype=np.float32)
        for layer, centroids in enumerate(self.centroids):
            reconstructed += centroids[arr[:, layer]]
        return reconstructed

    def save(self, path: str | Path) -> None:
        from genrec.core.engine import atomic_torch_save

        atomic_torch_save(
            {
                "tokenizer_type": "rqkmeans",
                "n_layers": self.num_layers,
                "codebook_size": self.codebook_size,
                "centroids": [c.copy() for c in self.centroids],
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "RqKmeansTokenizer":
        import sys
        import numpy as np
        import torch

        # Backwards-compat: ckpts saved with numpy 2.x reference `numpy._core` in
        # the pickle stream, which doesn't exist in numpy 1.x.
        if not hasattr(np, "_core"):
            sys.modules.setdefault("numpy._core", np.core)
            sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
            sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
        state = torch.load(str(path), map_location="cpu", weights_only=False)
        obj = cls(
            num_layers=int(state["n_layers"]),
            codebook_size=int(state["codebook_size"]),
        )
        obj.centroids = [np.asarray(c, dtype=np.float32) for c in state["centroids"]]
        return obj


class RqVaeTokenizer(ItemTokenizer):
    """Adapter exposing a trained ``RqVae`` neural model as an ``ItemTokenizer``."""

    def __init__(self, model: Any, device: Optional[str] = None, batch_size: int = 1024) -> None:
        import torch

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.model.eval()
        self.batch_size = batch_size
        self.num_layers = int(model.n_layers)
        self.codebook_size = int(model.codebook_size)

    def fit(self, embeddings: np.ndarray, **kwargs: Any) -> "RqVaeTokenizer":
        raise NotImplementedError(
            "RqVaeTokenizer wraps a trained RqVae; train via genrec.trainers.rqvae_trainer "
            "or pass a trained RqVae instance."
        )

    def encode(self, embeddings: np.ndarray) -> np.ndarray:
        import numpy as np
        import torch

        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(arr), self.batch_size):
                batch = torch.from_numpy(arr[start : start + self.batch_size]).to(self.device)
                out = self.model.get_semantic_ids(batch)
                chunks.append(out.sem_ids.detach().cpu().numpy().astype(np.int64))
        return np.concatenate(chunks, axis=0)

    def save(self, path: str | Path) -> None:
        from genrec.core.engine import atomic_torch_save

        atomic_torch_save({"model": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, model: Optional[Any] = None, **kwargs: Any) -> "RqVaeTokenizer":
        import torch

        if model is None:
            raise ValueError("RqVaeTokenizer.load requires an instantiated RqVae `model`")
        state = torch.load(str(path), map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        return cls(model=model, **kwargs)


# ---------------------------------------------------------------------------
# Lightweight tokenizer registry
# ---------------------------------------------------------------------------

_TOKENIZER_REGISTRY: Dict[str, Type[ItemTokenizer]] = {
    "rqkmeans": RqKmeansTokenizer,
    "rqvae": RqVaeTokenizer,
}


def register_tokenizer(name: str, cls: Type[ItemTokenizer]) -> None:
    _TOKENIZER_REGISTRY[name.lower()] = cls


def get_tokenizer(name: str) -> Type[ItemTokenizer]:
    key = name.lower()
    if key not in _TOKENIZER_REGISTRY:
        raise KeyError(f"Unknown tokenizer {name!r}; available: {sorted(_TOKENIZER_REGISTRY)}")
    return _TOKENIZER_REGISTRY[key]


def list_tokenizers() -> List[str]:
    return sorted(_TOKENIZER_REGISTRY)
