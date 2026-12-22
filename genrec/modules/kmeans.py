"""
kmeans
"""
from typing import NamedTuple, Optional

import numpy as np
import torch


def kmeans_init_(tensor: torch.Tensor, x: torch.Tensor):
    """
    kmeans_init_

    Args:
        tensor: torch.Tensor
        x: torch.Tensor
    """
    assert tensor.dim() == 2
    assert x.dim() == 2

    with torch.no_grad():
        k, _ = tensor.shape
        kmeans_out = Kmeans(k=k).run(x)
        tensor.data.copy_(kmeans_out.centroids.to(dtype=tensor.dtype, device=tensor.device))


class KmeansOutput(NamedTuple):
    """
    KmeansOutput
    """
    centroids: torch.Tensor
    assignment: torch.Tensor


class Kmeans:
    """
    Kmeans
    """
    def __init__(
        self,
        k: int,
        max_iters: Optional[int] = 100,
        stop_threshold: float = 1e-10
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        if max_iters is not None and max_iters < 0:
            raise ValueError(f"max_iters must be non-negative, got {max_iters}")
        self.k = k
        self.iters = max_iters
        self.stop_threshold = stop_threshold
        self.centroids = None
        self.assignment = None

    def _init_centroids(self, x: torch.Tensor) -> None:
        B, _ = x.shape
        if B == 0:
            raise ValueError("Cannot initialize Kmeans on an empty tensor")
        init_idx = np.random.choice(B, self.k, replace=B < self.k)
        self.centroids = x[init_idx, :].detach().clone()
        self.assignment = None

    @staticmethod
    def _work_dtype(x: torch.Tensor) -> torch.dtype:
        return torch.float64 if x.dtype == torch.float64 else torch.float32

    @classmethod
    def _assign(cls, x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
        dtype = cls._work_dtype(x)
        dists = torch.cdist(x.to(dtype), centroids.to(dtype), p=2.0)
        return dists.argmin(dim=1)

    def _update_centroids(self, x: torch.Tensor) -> None:
        dtype = self._work_dtype(x)
        x_work = x.to(dtype)
        centroid_idx = self._assign(x, self.centroids)
        counts = torch.bincount(centroid_idx, minlength=self.k)
        sums = torch.zeros_like(self.centroids, dtype=dtype)
        sums.index_add_(0, centroid_idx, x_work)

        alive = counts > 0
        self.centroids[alive] = (
            sums[alive] / counts[alive].unsqueeze(1).to(dtype)
        ).to(self.centroids.dtype)

        if not bool(alive.all().item()):
            dead_ids = (~alive).nonzero(as_tuple=False).squeeze(-1)
            err = (x_work - self.centroids[centroid_idx].to(dtype)).square().sum(dim=1)
            farthest = torch.argsort(err, descending=True)
            n = x.size(0)
            for idx_pos, cid in enumerate(dead_ids.tolist()):
                self.centroids[cid] = x[farthest[idx_pos % n]]

        self.assignment = centroid_idx

    def run(self, x: torch.Tensor) -> KmeansOutput:
        """
        Args:
            x: tensor of shape (B, D)

        Returns:
            KmeansOutput
        """
        self._init_centroids(x)

        i = 0
        while self.iters is None or i < self.iters:
            old_c = self.centroids.clone()
            self._update_centroids(x)
            if torch.norm((self.centroids - old_c).float(), dim=1).max() < self.stop_threshold:
                break
            i += 1

        self.assignment = self._assign(x, self.centroids)
        return KmeansOutput(
            centroids=self.centroids,
            assignment=self.assignment
        )
