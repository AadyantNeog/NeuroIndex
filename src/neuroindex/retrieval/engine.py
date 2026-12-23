"""The stage 1 search system over arXiv, loaded from disk."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import yaml

from neuroindex.retrieval.bm25 import BM25Retriever
from neuroindex.retrieval.dense import DenseRetriever, Encoder, HNSWRetriever
from neuroindex.retrieval.embed import ARXIV_CHUNK, load_embeddings
from neuroindex.retrieval.fusion import rrf

ROOT = Path(__file__).resolve().parents[3]


class Engine:
    def __init__(self, size: int, device: str | None = None,
                 search_on: str = "hnsw") -> None:
        """search_on: "hnsw" for serving; "cpu" or "cuda" for exact search in evaluations.

        Exact GPU search is quick back to back but slow after a pause, because an idle laptop
        GPU lowers its memory speed. See the latency section of the README.
        """
        self.size = size
        self.config = yaml.safe_load((ROOT / "configs" / "stage1.yaml").read_text())
        self.bm25 = BM25Retriever.load(ROOT / "data" / "bm25" / f"arxiv_{size}")
        encoder = Encoder(device)
        if search_on == "hnsw":
            self.dense = HNSWRetriever(encoder, self._hnsw_index())
        else:
            self.dense = DenseRetriever(encoder, self._vectors(), search_on)

    def _vectors(self) -> np.ndarray:
        return load_embeddings("arxiv", self.size, ARXIV_CHUNK)

    def _hnsw_index(self) -> faiss.IndexHNSWFlat:
        path = ROOT / "data" / "hnsw" / f"arxiv_{self.size}.faiss"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            partial = path.with_suffix(".partial")
            faiss.write_index(HNSWRetriever.build_index(self._vectors()), str(partial))
            partial.rename(path)
        return faiss.read_index(str(path))

    def merge(self, bm25_ids: np.ndarray, dense_ids: np.ndarray, k: int):
        fuse = self.config["rrf"]
        return rrf([bm25_ids, dense_ids], k, k=fuse["k"], weights=[1.0, fuse["dense_weight"]])

    def rank_all(self, queries: list[str], k: int) -> dict[str, np.ndarray]:
        """Top k positions from each system, for evaluation."""
        depth = self.config["depth"]
        bm25_ids, _ = self.bm25.search(queries, depth)
        dense_ids, _ = self.dense.search(queries, depth)
        return {"bm25": bm25_ids[:, :k], "dense": dense_ids[:, :k],
                "hybrid": self.merge(bm25_ids, dense_ids, k)[0]}
