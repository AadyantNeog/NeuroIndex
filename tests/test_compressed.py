import numpy as np
import pytest

from neuroindex.retrieval.compressed import METHODS, CompressedRetriever, Int8, Method


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(60, 384))
    vectors = (centres[rng.integers(0, 60, 6000)] + 0.7 * rng.normal(size=(6000, 384)) + 0.3)
    vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
    queries = vectors[:80] + 0.01 * rng.normal(size=(80, 384)).astype(np.float32)
    truth = np.argsort(-(queries @ vectors.T), axis=1)[:, :10]
    return vectors, queries, truth


def recall(method, data, multiplier=8):
    vectors, queries, truth = data
    ids, scores = CompressedRetriever(method, vectors, multiplier).search_vectors(queries, 10)
    assert ids.shape == (80, 10) and (np.diff(scores, axis=1) <= 1e-6).all()
    return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, truth)])


def test_rescoring_repairs_most_of_the_loss(data):
    got = {m.name: recall(m, data) for m in METHODS}
    assert got["float32"] == 1.0
    assert got["int8"] > 0.95
    assert got["binary"] < got["binary + bits"] < got["binary + float32"]
    assert got["binary + float32"] > 0.95


def test_int8_rounding_error_is_at_most_half_a_step(data):
    coder = Int8(data[0])
    error = np.abs(coder.decode(coder.encode(data[0])) - data[0])
    assert (error <= coder.step / 2 + 1e-6).all()


def test_memory_per_vector():
    sizes = {m.name: (m.memory_bytes(), m.disk_bytes()) for m in METHODS}
    assert sizes["float32"] == (1536, 0) and sizes["int8"] == (384, 0)
    assert sizes["binary + bits"] == (48, 0) and sizes["binary + float32"] == (48, 1536)


def test_works_on_a_memory_mapped_file(data, tmp_path):
    np.save(tmp_path / "v.npy", data[0])
    mapped = np.load(tmp_path / "v.npy", mmap_mode="r")
    assert recall(Method("x", "binary", "float32"), (mapped, *data[1:])) > 0.95
