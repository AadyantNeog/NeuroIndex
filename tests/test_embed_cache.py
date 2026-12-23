import numpy as np
import pytest

from neuroindex.retrieval import embed


class FakeEncoder:
    """Vector i is filled with the number in text i, so misplaced rows are easy to spot."""
    calls = 0

    def documents(self, texts):
        self.calls += len(texts)
        return np.array([[float(t)] * embed.DIM for t in texts], dtype=np.float32)


def test_growing_a_corpus_reuses_chunks_and_keeps_order(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "CACHE", tmp_path)
    texts, encoder = [str(i) for i in range(30)], FakeEncoder()
    embed.embed_to_disk("x", texts[:10], encoder, chunk=10)
    embed.embed_to_disk("x", texts[:20], encoder, chunk=20)  # leaves an overlapping file
    encoder.calls = 0
    out = embed.embed_to_disk("x", texts, encoder, chunk=10)
    assert out[:, 0].tolist() == list(range(30))
    assert encoder.calls == 20  # the first ten were reused


def test_missing_chunk_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "CACHE", tmp_path)
    with pytest.raises(FileNotFoundError):
        embed.load_embeddings("x", 10, 10)
