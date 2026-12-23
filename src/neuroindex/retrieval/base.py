"""The interface every retriever shares, so evaluation code never special-cases one."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Retriever(Protocol):
    def search(self, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (document positions, scores), both (n_queries, k), best first.

        Position -1 means "no result": BM25 can match fewer than k documents.
        """
        ...


def to_run(ids: np.ndarray, scores: np.ndarray, query_ids: list[str], doc_ids: list[str]) -> dict:
    """Convert positions to the {query: {doc: score}} form that ir_measures expects."""
    return {
        q: {doc_ids[i]: float(s) for i, s in zip(row, row_scores) if i >= 0}
        for q, row, row_scores in zip(query_ids, ids, scores)
    }
