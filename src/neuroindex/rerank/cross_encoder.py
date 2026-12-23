"""Rerank search results with a cross-encoder.

The embedding model reads the query and the paper separately, so it can be precomputed but never
compares their words directly. A cross-encoder reads both together, which is more accurate but
must run once per candidate, so it only sees the top few dozen results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
BASE_MODEL = ROOT / "data" / "raw" / "reranker-base"
MAX_TOKENS = 512


class CrossEncoder:
    def __init__(self, path: Path = BASE_MODEL, device: str = "cuda") -> None:
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=dtype)
        self.model.to(device).eval()

    @torch.inference_mode()
    def _forward(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        tensors = {k: torch.from_numpy(v).to(self.device) for k, v in batch.items()}
        return self.model(**tensors).logits[:, 0].float().cpu().numpy()

    def score(self, queries: list[str], texts: list[str], batch_size: int = 128) -> np.ndarray:
        """One relevance score per (query, text) pair. Higher is better; the scale is arbitrary."""
        # Similar lengths together, so short pairs are not padded to match long ones.
        order = np.argsort([len(q) + len(t) for q, t in zip(queries, texts)], kind="stable")
        out = np.empty(len(queries), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            batch = self.tokenizer([queries[i] for i in rows], [texts[i] for i in rows],
                                   truncation="only_second", max_length=MAX_TOKENS, padding=True,
                                   return_tensors="np")
            out[rows] = self._forward({k: v.astype(np.int64) for k, v in batch.items()})
        return out


class OnnxCrossEncoder(CrossEncoder):
    """The same model on the CPU through ONNX Runtime, which needs no PyTorch or GPU to serve.

    ONNX Runtime's GPU backend was tried and dropped: with varying text lengths its memory use
    grew until it filled the card. PyTorch covers the GPU.
    """

    def __init__(self, folder: Path, file: str = "model.onnx", threads: int = 6) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # the CPU has 6 fast cores; slow ones hold it back
        self.session = ort.InferenceSession(str(folder / file), options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(folder)

    def score(self, queries: list[str], texts: list[str], batch_size: int = 32) -> np.ndarray:
        return super().score(queries, texts, batch_size)

    def _forward(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        return self.session.run(["logits"], batch)[0][:, 0]


def rerank(candidates: np.ndarray, scores: np.ndarray, depth: int) -> np.ndarray:
    """Reorder the first `depth` candidates by score; leave the rest in place below them."""
    head = np.where(candidates[:, :depth] >= 0, scores[:, :depth], -np.inf)
    order = np.argsort(-head, axis=1, kind="stable")
    return np.concatenate([np.take_along_axis(candidates[:, :depth], order, axis=1),
                           candidates[:, depth:]], axis=1)


def blend(candidates: np.ndarray, scores: np.ndarray, depth: int, weight: float | None,
          k: int = 30) -> np.ndarray:
    """Combine the search order with the reranker's order instead of trusting either alone.

    Uses the same rank-based merging as the hybrid search. weight is how much the reranker counts
    relative to the search order; None means the reranker decides alone.
    """
    if weight is None:
        return rerank(candidates, scores, depth)
    head = np.where(candidates[:, :depth] >= 0, scores[:, :depth], -np.inf)
    rank = np.argsort(np.argsort(-head, axis=1, kind="stable"), axis=1, kind="stable") + 1
    position = np.arange(1, head.shape[1] + 1)
    merged = np.where(candidates[:, :depth] >= 0, 1 / (k + position) + weight / (k + rank), -np.inf)
    return rerank(candidates, merged, depth)
