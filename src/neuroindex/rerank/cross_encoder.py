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
    def score(self, queries: list[str], texts: list[str], batch_size: int = 128) -> np.ndarray:
        """One relevance score per (query, text) pair. Higher is better; the scale is arbitrary."""
        # Similar lengths together, so short pairs are not padded to match long ones.
        order = np.argsort([len(q) + len(t) for q, t in zip(queries, texts)], kind="stable")
        out = np.empty(len(queries), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            batch = self.tokenizer([queries[i] for i in rows], [texts[i] for i in rows],
                                   truncation="only_second", max_length=MAX_TOKENS, padding=True,
                                   return_tensors="pt").to(self.device)
            out[rows] = self.model(**batch).logits[:, 0].float().cpu().numpy()
        return out


def rerank(candidates: np.ndarray, scores: np.ndarray, depth: int) -> np.ndarray:
    """Reorder the first `depth` candidates by score; leave the rest in place below them."""
    head = np.where(candidates[:, :depth] >= 0, scores[:, :depth], -np.inf)
    order = np.argsort(-head, axis=1, kind="stable")
    return np.concatenate([np.take_along_axis(candidates[:, :depth], order, axis=1),
                           candidates[:, depth:]], axis=1)
