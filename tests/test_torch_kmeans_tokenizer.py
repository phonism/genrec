"""Regression tests for _torch_kmeans_layer and RqKmeansTokenizer."""

import numpy as np
import pytest

from genrec.core.tokenizer import RqKmeansTokenizer, _torch_kmeans_layer


def test_torch_kmeans_single_cluster_updates_centroid_to_mean():
    data = np.array([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0]], dtype=np.float32)
    centroids, codes = _torch_kmeans_layer(data, k=1, max_iter=10, seed=0, device="cpu")
    assert codes.tolist() == [0, 0, 0]
    assert centroids[0] == pytest.approx([2.0, 4.0], abs=1e-5)


def test_rqkmeans_tokenizer_single_codebook_entry_computes_mean():
    data = np.array([[1.0, 2.0], [3.0, 6.0]], dtype=np.float32)
    tok = RqKmeansTokenizer(num_layers=1, codebook_size=1, backend="torch", seed=0, device="cpu")
    tok.fit(data)
    assert tok.centroids[0][0] == pytest.approx([2.0, 4.0], abs=1e-5)


def test_torch_kmeans_rejects_non_positive_k():
    data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="positive"):
        _torch_kmeans_layer(data, k=0, device="cpu")
    with pytest.raises(ValueError, match="positive"):
        RqKmeansTokenizer(num_layers=1, codebook_size=0)
    with pytest.raises(ValueError, match="positive"):
        RqKmeansTokenizer(num_layers=0, codebook_size=2)


def test_modules_kmeans_terminates_on_duplicate_points_and_small_batch():
    import torch
    from genrec.modules.kmeans import Kmeans, kmeans_init_

    # Fewer unique points than k previously risked an unbounded loop.
    dup = torch.tensor([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]])
    out = Kmeans(k=3).run(dup)
    assert out.centroids.shape == (3, 2)
    assert out.assignment.shape == (4,)

    # Batch smaller than k must sample with replacement instead of raising.
    small = torch.tensor([[0.0, 0.0], [2.0, 4.0]])
    weight = torch.empty((4, 2))
    kmeans_init_(weight, small)
    assert torch.isfinite(weight).all()

    # Single-cluster initialization converges to exact mean.
    single = torch.empty((1, 2))
    kmeans_init_(single, small)
    assert single[0].tolist() == pytest.approx([1.0, 2.0], abs=1e-5)


def test_rqkmeans_dead_reinit_performs_m_step_mean_update(monkeypatch):
    import sklearn.cluster
    from genrec.models.rqkmeans import RqKmeans

    # Force a dead cluster (cluster 1 gets 0 assignments from initial sklearn fit)
    # and verify dead_reinit reseeds + runs an M-step to update the new centroid
    # to the mean of points reassigned to it.
    class FakeKMeans:
        def __init__(self, *args, **kwargs):
            self.cluster_centers_ = None

        def fit(self, X):
            # Cluster 0 sits near origin; cluster 1 sits far away so it gets 0 items.
            self.cluster_centers_ = np.array([[0.0, 0.0], [1000.0, 1000.0]], dtype=np.float32)
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=np.int64)

    monkeypatch.setattr(sklearn.cluster, "KMeans", FakeKMeans)
    # Two points near origin, two points near (10, 0): after reseeding cluster 1
    # to the farthest point (11, 0), both (9, 0) and (11, 0) are closer to it,
    # so the M-step must move cluster 1 to their mean (10, 0).
    data = np.array([[0.0, 0.0], [0.2, 0.0], [9.0, 0.0], [11.0, 0.0]], dtype=np.float32)
    rq = RqKmeans(n_layers=1, codebook_size=2, backend="full", dead_reinit=True)
    rq.fit(data)
    assert rq.centroids[0][0] == pytest.approx([0.1, 0.0], abs=1e-5)
    assert rq.centroids[0][1] == pytest.approx([10.0, 0.0], abs=1e-5)
