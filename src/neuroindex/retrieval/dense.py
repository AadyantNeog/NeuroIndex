"""Embedding search with exact nearest neighbours.

Texts become 384-number vectors placed so that similar meanings sit close together.
Search here is exact (every vector is compared), which gives the ground truth needed later
to measure how much an approximate or compressed index loses.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "data" / "raw" / "bge-small"
# bge was trained with this prefix on queries only. Leaving it out lowers scores silently.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder:
    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(str(MODEL_PATH), device=self.device)
        if self.device == "cuda":
            self.model.half()

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        # Normalised vectors make the inner product equal to cosine similarity.
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False
                                 ).astype(np.float32)

    def documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self._encode(texts, batch_size)

    def queries(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self._encode([QUERY_PREFIX + t for t in texts], batch_size)


class DenseRetriever:
    """Exact search, on the CPU (FAISS) or the GPU (one matrix multiplication).

    Both compare every vector at full precision. The GPU copy costs 768 MB of VRAM at 500k.
    """

    def __init__(self, encoder: Encoder, vectors: np.ndarray, backend: str = "cpu") -> None:
        self.encoder, self.backend = encoder, backend
        if backend == "cuda":
            self.matrix = torch.from_numpy(vectors).to("cuda")
        elif backend == "cpu":
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
        else:
            raise ValueError(f"Unknown backend {backend!r}")

    def search_vectors(self, vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.backend == "cpu":
            scores, ids = self.index.search(vectors, min(k, self.index.ntotal))
            return ids, scores
        found_ids, found_scores = [], []
        for start in range(0, len(vectors), 64):  # bounds VRAM: 64 x 500k scores is 128 MB
            batch = torch.from_numpy(vectors[start:start + 64]).to("cuda")
            top = torch.topk(batch @ self.matrix.T, min(k, len(self.matrix)))
            found_ids.append(top.indices.cpu().numpy())
            found_scores.append(top.values.cpu().numpy())
        return np.concatenate(found_ids), np.concatenate(found_scores)

    def search(self, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        return self.search_vectors(self.encoder.queries(queries), k)


class HNSWRetriever(DenseRetriever):
    """Approximate search over a graph linking each vector to its near neighbours.

    A query walks the graph instead of scanning everything, so it reads little memory and stays
    fast even when the machine has been idle. The price is occasionally missing a true
    neighbour. ef is how many candidates the walk keeps: higher is slower but misses less.
    """

    LINKS, EF_BUILD, EF_SEARCH = 32, 100, 400

    def __init__(self, encoder: Encoder, index: faiss.IndexHNSWFlat,
                 ef: int = EF_SEARCH) -> None:
        self.encoder, self.backend, self.index = encoder, "hnsw", index
        self.index.hnsw.efSearch = ef

    @classmethod
    def build_index(cls, vectors: np.ndarray) -> faiss.IndexHNSWFlat:
        index = faiss.IndexHNSWFlat(vectors.shape[1], cls.LINKS, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = cls.EF_BUILD
        index.add(vectors)
        return index

    def search_vectors(self, vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores, ids = self.index.search(vectors, min(k, self.index.ntotal))
        return ids, scores
