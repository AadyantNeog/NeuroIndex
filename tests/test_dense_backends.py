import numpy as np
import pytest
import torch

from neuroindex.retrieval.dense import DenseRetriever, HNSWRetriever


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_and_cpu_return_the_same_results():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(5000, 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = vectors[:150] + 0.01  # more than one GPU batch
    cpu = DenseRetriever(None, vectors, "cpu").search_vectors(queries, 100)
    gpu = DenseRetriever(None, vectors, "cuda").search_vectors(queries, 100)
    assert (cpu[0][:, 0] == gpu[0][:, 0]).all()
    assert np.mean([len(set(a) & set(b)) / 100 for a, b in zip(cpu[0], gpu[0])]) > 0.999
    np.testing.assert_allclose(cpu[1], gpu[1], atol=1e-5)


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        DenseRetriever(None, np.zeros((1, 384), dtype=np.float32), "tpu")


def test_hnsw_finds_nearly_all_true_neighbours():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(50, 384))
    vectors = (centres[rng.integers(0, 50, 5000)] + rng.normal(size=(5000, 384))).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    exact, _ = DenseRetriever(None, vectors).search_vectors(vectors[:100], 10)
    found, _ = HNSWRetriever(None, HNSWRetriever.build_index(vectors)).search_vectors(
        vectors[:100], 10)
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact, found)]) > 0.95
