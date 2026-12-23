"""The one final test of stage 2. Refuses to run again once results exist.

Every setting was fixed on dev data beforehand: the model in configs/stage2.yaml, and for each
comparison model its own best dev option. Comparisons are reported whichever way they come out.
"""

from __future__ import annotations

import json
import sys

import torch
import yaml

from neuroindex.evaluation import datasets as ds
from neuroindex.evaluation.metrics import paired_bootstrap
from neuroindex.evaluation.record import save
from neuroindex.rerank.cross_encoder import BASE_MODEL, CrossEncoder, blend
from neuroindex.rerank.distill import TEACHER
from neuroindex.rerank.evaluate import ROOT, Task

RESULT = ROOT / "results" / "rerank_test.json"
LABEL_TRAINED = "wrapped-lr5e-5-ep2"  # best model trained on right/wrong labels
TEACHER_OPTION = {"depth": 20, "weight": 2.0}  # best dev average in rerank_teacher_dev.json


def dev_option(name: str) -> dict:
    top = json.loads((ROOT / "results" / f"rerank_dev_{name}.json").read_text())["results"]
    return {k: top["options"][0][k] for k in ("depth", "weight")}


def main() -> None:
    if RESULT.exists():
        sys.exit(f"{RESULT.name} exists. The test sets are read once, so this will not run again.")
    final = yaml.safe_load((ROOT / "configs" / "stage2.yaml").read_text())
    models = ROOT / "data" / "models"
    systems = {
        "untuned": (BASE_MODEL, dev_option("untuned")),
        "label_trained": (models / LABEL_TRAINED, dev_option(LABEL_TRAINED)),
        "final": (models / final["model"], {k: final[k] for k in ("depth", "weight")}),
        "teacher": (TEACHER, TEACHER_OPTION),
    }
    tasks = [Task(name, "test", final=True) for name in ds.NAMES]
    metrics = {t.name: {"hybrid": t.metrics(t.candidates)} for t in tasks}
    for system, (path, option) in systems.items():
        model = CrossEncoder(path)
        for task in tasks:
            full, task.candidates = task.candidates, task.candidates[:, :option["depth"]]
            scores = task.score_candidates(model, batch_size=32)
            task.candidates = full
            metrics[task.name][system] = task.metrics(blend(full, scores, **option))
            if system == "untuned":  # the usual way to use a reranker, for reference
                metrics[task.name]["untuned_alone"] = task.metrics(
                    blend(full, scores, option["depth"], None))
        del model
        torch.cuda.empty_cache()
        print(f"{system} done", flush=True)
    pairs = (("hybrid", "final"), ("untuned", "final"), ("label_trained", "final"),
             ("hybrid", "label_trained"), ("hybrid", "teacher"), ("final", "teacher"))
    results = {name: {
        "systems": {s: {m: round(float(v.mean()), 4) for m, v in values.items()}
                    for s, values in by_system.items()},
        "ndcg10_change": {f"{b} vs {a}": paired_bootstrap(by_system[a]["nDCG@10"],
                                                          by_system[b]["nDCG@10"])
                          for a, b in pairs},
    } for name, by_system in metrics.items()}
    save("rerank_test", {"final": final, "options": {s: o for s, (_, o) in systems.items()}},
         results)
    for name, result in results.items():
        print(f"\n{name}")
        for system, values in result["systems"].items():
            print(f"  {system:14}", values)
        for pair, t in result["ndcg10_change"].items():
            print(f"  {pair:24} {t['diff']:+.4f} [{t['low']:+.4f}, {t['high']:+.4f}]")


if __name__ == "__main__":
    main()
