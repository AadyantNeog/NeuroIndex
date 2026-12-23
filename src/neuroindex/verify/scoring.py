"""Precision, recall and F1 per label, with intervals that respect claims."""

from __future__ import annotations

import numpy as np

from neuroindex.verify.claims import CONTRADICTED, LABELS


def label_scores(truth: list[str], predicted: list[str]) -> dict:
    """precision: of the pairs given this label, how many deserve it.
    recall: of the pairs that deserve it, how many were found. F1 balances the two."""
    t, p, out = np.array(truth), np.array(predicted), {}
    for label in LABELS:
        hit = int(((t == label) & (p == label)).sum())
        given, real = int((p == label).sum()), int((t == label).sum())
        precision, recall = hit / given if given else 0.0, hit / real if real else 0.0
        f1 = 2 * precision * recall / (precision + recall) if hit else 0.0
        out[label] = {"precision": round(precision, 4), "recall": round(recall, 4),
                      "f1": round(f1, 4), "count": real}
    out["macro_f1"] = round(float(np.mean([out[label]["f1"] for label in LABELS])), 4)
    out["accuracy"] = round(float((t == p).mean()), 4)
    return out


def confusion(truth: list[str], predicted: list[str]) -> dict[str, dict[str, int]]:
    return {t: {p: sum(a == t and b == p for a, b in zip(truth, predicted)) for p in LABELS}
            for t in LABELS}


def bootstrap(claim_ids: list[str], truth: list[str], systems: dict[str, list[str]],
              n: int = 2000, seed: int = 13) -> dict:
    """95% intervals for macro F1 and contradiction F1, and for each system minus the first.

    Whole claims are resampled, because pairs from one claim are not independent.
    """
    rng, codes = np.random.default_rng(seed), {label: i for i, label in enumerate(LABELS)}
    rows: dict[str, list[int]] = {}
    for i, claim in enumerate(claim_ids):
        rows.setdefault(claim, []).append(i)
    groups, width = list(rows.values()), len(LABELS)
    t = np.array([codes[x] for x in truth])
    tables = {}  # per claim, a 3x3 count table: summing tables is much faster than rescoring
    for name, predicted in systems.items():
        cell = t * width + np.array([codes[x] for x in predicted])
        tables[name] = np.array([np.bincount(cell[g], minlength=width**2) for g in groups])
    draws = {name: [] for name in systems}
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        for name, table in tables.items():
            m = table[pick].sum(axis=0).reshape(width, width)
            f1 = 2 * np.diag(m) / np.maximum(m.sum(axis=0) + m.sum(axis=1), 1)
            draws[name].append((f1.mean(), f1[codes[CONTRADICTED]]))
    arrays = {name: np.array(values) for name, values in draws.items()}

    def interval(values: np.ndarray) -> list[float]:
        return [round(float(x), 4) for x in np.percentile(values, [2.5, 97.5])]

    first = next(iter(systems))
    return {name: {"macro_f1": interval(a[:, 0]), "contradicted_f1": interval(a[:, 1]),
                   **({} if name == first else {
                       f"macro_f1_minus_{first}": interval(a[:, 0] - arrays[first][:, 0])})}
            for name, a in arrays.items()}
