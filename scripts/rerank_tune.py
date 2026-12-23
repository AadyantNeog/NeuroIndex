"""Fine-tune reranker variants and compare them on dev splits. Test data is never read.

  python scripts/rerank_tune.py untuned          # the starting model, with the same options
  python scripts/rerank_tune.py NAME [NAME ...]  # train and score variants from VARIANTS
  python scripts/rerank_tune.py choose           # write configs/stage2.yaml from all results
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from neuroindex.evaluation import datasets as ds
from neuroindex.evaluation.record import save
from neuroindex.rerank.cross_encoder import BASE_MODEL, CrossEncoder, blend
from neuroindex.rerank.evaluate import Task
from neuroindex.rerank.train import Settings, train

ROOT = Path(__file__).resolve().parents[1]
DEPTHS, WEIGHTS = (10, 20, 50), (None, 0.5, 1.0, 2.0, 4.0)
# Reranking time grows with depth, so take the shallowest depth within this much of the best mean.
DEPTH_TOLERANCE = 0.002
VARIANTS = {s.name: s for s in (
    Settings("base-lr2e-5-ep1"),
    Settings("wrapped-lr2e-5-ep2", epochs=2, wrap_share=0.4),
    Settings("wrapped-lr5e-5-ep2", learning_rate=5e-5, epochs=2, wrap_share=0.4),
    Settings("distill-lr5e-5-ep2", learning_rate=5e-5, epochs=2, wrap_share=0.4, teacher=True),
    Settings("distill-lr1e-4-ep3", learning_rate=1e-4, epochs=3, wrap_share=0.4, teacher=True),
)}


def evaluate(path: Path, tasks: list[Task]) -> dict:
    model = CrossEncoder(path)
    scored = []
    for task in tasks:
        full = task.candidates
        task.candidates = full[:, :max(DEPTHS)]
        scored.append(task.score_candidates(model))
        task.candidates = full
    rows = []
    for depth, weight in itertools.product(DEPTHS, WEIGHTS):
        ndcg = [float(t.metrics(blend(t.candidates, s, depth, weight))["nDCG@10"].mean())
                for t, s in zip(tasks, scored)]
        rows.append({"depth": depth, "weight": weight, "ndcg10": [round(x, 4) for x in ndcg],
                     "mean": round(float(np.mean(ndcg)), 4)})
    del model
    torch.cuda.empty_cache()
    return sorted(rows, key=lambda r: -r["mean"])


def cheapest_good_option(options: list[dict]) -> dict:
    floor = max(o["mean"] for o in options) - DEPTH_TOLERANCE - 1e-9
    return min((o for o in options if o["mean"] >= floor), key=lambda o: (o["depth"], -o["mean"]))


def choose() -> None:
    best = None
    for path in sorted((ROOT / "results").glob("rerank_dev_*.json")):
        content = json.loads(path.read_text())
        name, top = content["config"]["model"], content["results"]["options"][0]
        print(f"{name:18}", top)
        if name != "untuned" and (best is None or top["mean"] > best[1]["mean"]):
            best = (name, top, content["results"]["options"])
        if name == "untuned":
            untuned = top
    option = cheapest_good_option(best[2])
    (ROOT / "configs" / "stage2.yaml").write_text(
        "# Chosen on dev splits by scripts/rerank_tune.py choose. Do not edit by hand.\n"
        + yaml.safe_dump({"model": best[0], "depth": option["depth"], "weight": option["weight"],
                          "untuned": {"depth": untuned["depth"], "weight": untuned["weight"]}},
                         sort_keys=False))
    print("chosen:", best[0], option)


def main() -> None:
    names = sys.argv[1:]
    if names == ["choose"]:
        return choose()
    tasks = [Task(name, "dev") for name in ds.NAMES]
    for name in names:
        path, stats = (BASE_MODEL, {}) if name == "untuned" else train(VARIANTS[name])
        rows = evaluate(path, tasks)
        save(f"rerank_dev_{name}", {"model": name, "datasets": list(ds.NAMES)},
             {"training": stats, "options": rows})
        print(name, {k: stats[k] for k in ("steps", "seconds", "loss_first_100", "loss_last_100")
                     if k in stats})
        plain = [r for r in rows if r["weight"] is None]
        for label, group in (("best", rows[:3]), ("reranker alone", plain)):
            for row in group:
                print(f"   {label:15}", row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
