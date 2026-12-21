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
