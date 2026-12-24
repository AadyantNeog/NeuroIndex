"""Do the arXiv findings survive if a person disagrees with the AI labels everywhere?

A person judged 50 of the AI-labelled pairs and often differed. This measures that disagreement, then
redraws every AI label from what the person tended to say when the AI gave that grade, many times
over, and rescores the systems. Usage: label_robustness.py 500000 --rerank
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter

import label
import numpy as np

from neuroindex.evaluation.metrics import per_query
from neuroindex.evaluation.record import ROOT, save

DRAWS = 500


def agreement(pairs: list[tuple[int, int]], same) -> dict[str, float]:
    a, b = [same(x) for x, _ in pairs], [same(y) for _, y in pairs]
    n = len(pairs)
    share = sum(x == y for x, y in zip(a, b)) / n
    chance = sum(a.count(v) * b.count(v) for v in set(a) | set(b)) / n**2
    return {"agreement": round(share, 3), "kappa": round((share - chance) / (1 - chance), 2)}


def main(size: int) -> None:
    human, model = {}, {}
    for line in label.LABELS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        kind = human if row["labeller"] == label.HUMAN else model
        kind[row["question_id"], row["arxiv_id"]] = row["grade"]
    both = [(human[k], model[k]) for k in human if k in model]
    # How often the person gave each grade, for each AI grade. Adding one avoids zero chances.
    said = {ai: np.array([sum(h == g and m == ai for h, m in both) + 1 for g in range(3)], float)
            for ai in range(3)}
    said = {ai: counts / counts.sum() for ai, counts in said.items()}

    questions = label.read_questions()
    rankings, runs = label.rank(size, questions), {}
    for row, qid in enumerate(questions):
        info = label.papers(label.pool(rankings, row, qid))
        for system, ranked in rankings.items():
            runs.setdefault(system, {})[qid] = {info[int(p)][0]: float(label.POOL - i)
                                                for i, p in enumerate(ranked[row]) if p >= 0}
    con = sqlite3.connect(ROOT / "data" / "arxiv.sqlite")
    inside = {r[0] for r in con.execute("SELECT arxiv_id FROM papers WHERE pos < ?", (size,))}
    con.close()
    base = [(q, d, g) for (q, d), g in model.items() if q in questions and d in inside]
    pairs = [("bm25", "hybrid"), ("dense", "hybrid")]
    pairs += [("hybrid", "reranked")] if "reranked" in runs else []
    rng, wins = np.random.default_rng(13), {f"{b} vs {a}": [] for a, b in pairs}
    for _ in range(DRAWS):
        qrels: dict[str, dict[str, int]] = {q: {} for q in questions}
        for q, d, g in base:
            grade = human.get((q, d))
            if grade is None:
                grade = int(rng.choice(3, p=said[g]))
            if grade:
                qrels[q][d] = grade
        qrels = {q: docs for q, docs in qrels.items() if docs}
        means = {s: per_query(qrels, {q: run[q] for q in qrels})["nDCG@10"].mean()
                 for s, run in runs.items()}
        for a, b in pairs:
            wins[f"{b} vs {a}"].append(means[b] - means[a])
    result = {
        "pairs_judged_by_both": len(both),
        "directly_relevant_or_not": agreement(both, lambda g: g == 2),
        "partly_or_better": agreement(both, lambda g: g > 0),
        "human_and_model_grades": {f"human {h}, model {m}": n
                                   for (h, m), n in sorted(Counter(both).items())},
        "redrawn_labels": {name: {"share_of_draws_with_the_same_winner": round(float(np.mean(
            np.array(d) > 0)), 3), "median_change": round(float(np.median(d)), 4)}
            for name, d in wins.items()}}
    save(f"label_robustness_{size}", {"draws": DRAWS}, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]))
