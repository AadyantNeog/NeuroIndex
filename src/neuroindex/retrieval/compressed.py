"""Smaller embeddings: int8 and binary, with optional rescoring.

float32 stores each of the 384 numbers in 4 bytes. int8 keeps one byte per number, rounding it to
one of 256 levels. Binary keeps a single bit: is the number above or below average? Binary vectors
are compared by counting differing bits, which is very fast but coarse.

Rescoring repairs most of the damage. The small vectors pick a generous shortlist, then a more precise
version of only those few is used to put them in order. The precise vectors can stay on disk,
because each query reads just a few hundred of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

BYTES = {"float32": 4.0, "int8": 1.0, "binary": 1 / 8}


@dataclass(frozen=True)
class Method:
    name: str
    stored: str  # what is kept in memory: float32, int8 or binary
    rescore: str | None = None  # None, "bits", "int8" or "float32"

    def memory_bytes(self, dimensions: int = 384) -> float:
        """Per vector, in memory. Rescoring vectors other than the bits stay on disk."""
        return dimensions * BYTES[self.stored]

    def disk_bytes(self, dimensions: int = 384) -> float:
        return dimensions * BYTES[self.rescore] if self.rescore in ("int8", "float32") else 0.0


METHODS = (
    Method("float32", "float32"),
    Method("int8", "int8"),
    Method("int8 + float32", "int8", "float32"),
    Method("binary", "binary"),
    Method("binary + bits", "binary", "bits"),
    Method("binary + int8", "binary", "int8"),
    Method("binary + float32", "binary", "float32"),
)


class Int8:
    """Each dimension gets its own scale, from the smallest to the largest value seen."""

    def __init__(self, vectors: np.ndarray) -> None:
        self.low = vectors.min(axis=0)
        self.step = np.maximum((vectors.max(axis=0) - self.low) / 255, 1e-12)

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        return np.clip(np.rint((vectors - self.low) / self.step), 0, 255).astype(np.uint8)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return codes.astype(np.float32) * self.step + self.low


class CompressedRetriever:
    """vectors may be a memory-mapped file: it is only read in full once, to build the index."""

    def __init__(self, method: Method, vectors: np.ndarray, multiplier: int = 4,
                 int8_codes: np.ndarray | None = None) -> None:
        self.method, self.multiplier, self.vectors = method, multiplier, vectors
        dimensions, self.int8 = vectors.shape[1], None
        if method.stored == "float32":
            self.index = faiss.IndexFlatIP(dimensions)
            self.index.add(np.ascontiguousarray(vectors))
        elif method.stored == "int8":
            self.index = faiss.IndexScalarQuantizer(
                dimensions, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
            self.index.train(np.ascontiguousarray(vectors))
            self.index.add(np.ascontiguousarray(vectors))
        else:
            # Embedding values are not centred on zero, so "above average" keeps more information
            # than "above zero".
            self.mean = np.asarray(vectors.mean(axis=0), dtype=np.float32)
            self.bits = self._to_bits(vectors)
            self.index = faiss.IndexBinaryFlat(dimensions)
            self.index.add(self.bits)
        if method.rescore == "int8":
            self.int8 = Int8(vectors)
            self.codes = self.int8.encode(vectors) if int8_codes is None else int8_codes

    def _to_bits(self, vectors: np.ndarray) -> np.ndarray:
        out = np.empty((len(vectors), vectors.shape[1] // 8), dtype=np.uint8)
        for start in range(0, len(vectors), 50_000):  # keeps the temporary array small
            out[start:start + 50_000] = np.packbits(vectors[start:start + 50_000] > self.mean, axis=1)
        return out

    def _precise(self, query: np.ndarray, rows: np.ndarray) -> np.ndarray:
        if self.method.rescore == "bits":  # full-precision query against +1/-1 vectors
            signs = np.unpackbits(self.bits[rows], axis=1).astype(np.float32) * 2 - 1
            return signs @ (query - self.mean)
        if self.method.rescore == "int8":
            return self.int8.decode(self.codes[rows]) @ query
        return np.asarray(self.vectors[rows]) @ query

    def search_vectors(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        total = self.index.ntotal
        want = min(total, k * self.multiplier if self.method.rescore else k)
        if self.method.stored == "binary":
            distance, ids = self.index.search(self._to_bits(queries), want)
            scores = -distance.astype(np.float32)
        else:
            scores, ids = self.index.search(queries, want)
        if self.method.rescore:
            for row, query in enumerate(queries):
                found = np.sort(ids[row])  # in file order, so reads from disk are sequential
                precise = self._precise(query, found)
                best = np.argsort(-precise, kind="stable")
                ids[row], scores[row] = found[best], precise[best]
        return ids[:, :k].astype(np.int64), scores[:, :k]
