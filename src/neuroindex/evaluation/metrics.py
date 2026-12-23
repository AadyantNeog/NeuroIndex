"""Ranking metrics (via ir_measures) and paired significance testing."""

from __future__ import annotations

import ir_measures
import numpy as np
from ir_measures import RR, R, nDCG

MEASURES = {"nDCG@10": nDCG @ 10, "Recall@10": R @ 10, "MRR@10": RR @ 10, "Recall@100": R @ 100}

Run = dict[str, dict[str, float]]


def per_query(qrels: dict[str, dict[str, int]], run: Run) -> dict[str, np.ndarray]:
    """Metric arrays ordered by sorted query id. A query with no results scores 0."""
    order = sorted(qrels)
    position = {q: i for i, q in enumerate(order)}
    names = {measure: name for name, measure in MEASURES.items()}
    out = {name: np.zeros(len(order)) for name in MEASURES}
    for row in ir_measures.iter_calc(list(MEASURES.values()), qrels, run):
        out[names[row.measure]][position[row.query_id]] = row.value
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 13) -> dict:
    """Mean of (b - a) with a 95% interval, resampling queries.

    Both systems are scored on the same resampled queries, so variation in query
    difficulty cancels out. An interval containing 0 means the gap could be chance.
    """
    if a.shape != b.shape:
        raise ValueError("Paired test needs the same queries for both systems")
    diff = b - a
    rng = np.random.default_rng(seed)
    means = np.concatenate([
        diff[rng.integers(0, len(diff), (500, len(diff)))].mean(axis=1) for _ in range(n // 500)
    ])
    low, high = np.percentile(means, [2.5, 97.5])
    return {"diff": float(diff.mean()), "low": float(low), "high": float(high),
            "significant": bool(low > 0 or high < 0)}


def latency_summary(ms: list[float] | np.ndarray) -> dict[str, float]:
    ms = np.asarray(ms)
    return {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95)),
            "mean": float(ms.mean()), "n": len(ms)}
