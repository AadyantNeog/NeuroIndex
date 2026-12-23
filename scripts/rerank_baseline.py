"""How does the reranker do before fine-tuning? Dev splits only."""

from __future__ import annotations

import time

from neuroindex.evaluation import datasets as ds
from neuroindex.evaluation.metrics import paired_bootstrap
from neuroindex.evaluation.record import save
from neuroindex.rerank.cross_encoder import CrossEncoder, rerank
from neuroindex.rerank.evaluate import Task

DEPTHS = (10, 20, 50, 100)

if __name__ == "__main__":
    results = {}
    tasks = [Task(name, "dev") for name in ds.NAMES]
    model = CrossEncoder()
    for task in tasks:
        began = time.perf_counter()
        scores = task.score_candidates(model)
        rate = scores.size / (time.perf_counter() - began)
        base = task.metrics(task.candidates)["nDCG@10"]
        row = {"hybrid": round(float(base.mean()), 4)}
        for depth in DEPTHS:
            new = task.metrics(rerank(task.candidates, scores, depth))["nDCG@10"]
            t = paired_bootstrap(base, new)
            row[f"rerank_{depth}"] = round(float(new.mean()), 4)
            row[f"rerank_{depth}_change"] = [round(t[k], 4) for k in ("diff", "low", "high")]
        results[task.name] = row
        print(task.name, f"({rate:,.0f} pairs/s)", row, flush=True)
    save("rerank_baseline_dev", {"model": "ms-marco-MiniLM-L6-v2", "depths": DEPTHS}, results)
