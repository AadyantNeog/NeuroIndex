"""Reciprocal Rank Fusion: merge rankings by position rather than by score.

BM25 scores are unbounded and cosine similarities are not, so adding them directly would let
one dominate. RRF gives each document 1 / (k + rank) from each list and sums them. A larger k
flattens the advantage of the very top ranks.
"""

from __future__ import annotations

import numpy as np


def rrf(rankings: list[np.ndarray], k_out: int, k: int = 60,
        weights: list[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    weights = weights or [1.0] * len(rankings)
    n_queries = len(rankings[0])
    out_ids = np.full((n_queries, k_out), -1, dtype=np.int64)
    out_scores = np.zeros((n_queries, k_out), dtype=np.float32)
    for row in range(n_queries):
        scores: dict[int, float] = {}
        for ranking, weight in zip(rankings, weights):
            for rank, doc in enumerate(ranking[row].tolist(), start=1):
                if doc >= 0:
                    scores[doc] = scores.get(doc, 0.0) + weight / (k + rank)
        # Ties are broken by document position so that runs are repeatable.
        best = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k_out]
        for col, (doc, score) in enumerate(best):
            out_ids[row, col], out_scores[row, col] = doc, score
    return out_ids, out_scores
