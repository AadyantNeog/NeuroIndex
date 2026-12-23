"""Check that the ONNX versions rank like PyTorch, and time them. Dev data only.

  python scripts/rerank_parity.py parity   # works on a busy machine
  python scripts/rerank_parity.py timing   # refuses unless the machine is quiet
"""

from __future__ import annotations

import sys
import time

import numpy as np
import yaml

from neuroindex.evaluation import datasets as ds
from neuroindex.evaluation.metrics import latency_summary
from neuroindex.evaluation.quiet import require_quiet
from neuroindex.evaluation.record import save
from neuroindex.rerank.cross_encoder import CrossEncoder, OnnxCrossEncoder, blend
from neuroindex.rerank.evaluate import ROOT, Task
from neuroindex.rerank.export import chosen_model

PAUSED, BACK_TO_BACK, WARMUP = 30, 60, 10
QUERIES = 50  # per benchmark: enough to compare rankings, not to measure quality


def time_model(model, task: Task, depth: int, pause: float, count: int) -> dict:
    times = []
    for i in range(WARMUP + count):
        row = i % len(task.queries)
        texts = [task.corpus.texts[d] for d in task.candidates[row, :depth]]
        if pause and i >= WARMUP:
            time.sleep(pause)
        began = time.perf_counter()
        model.score([task.queries[row]] * depth, texts)
        if i >= WARMUP:
            times.append((time.perf_counter() - began) * 1000)
    return {k: round(v, 1) for k, v in latency_summary(times).items()}


def main(mode: str) -> None:
    machine_before = require_quiet() if mode == "timing" else None
    config = yaml.safe_load((ROOT / "configs" / "stage2.yaml").read_text())
    depth, weight, folder = config["depth"], config["weight"], chosen_model()
    tasks = [Task(name, "dev") for name in ds.NAMES]
    for task in tasks:
        task.candidates = task.candidates[:QUERIES, :depth]
        task.queries, task.qids = task.queries[:QUERIES], task.qids[:QUERIES]
    builders = {
        "pytorch-gpu-fp16": lambda: CrossEncoder(folder),
        "onnx-cpu-fp32": lambda: OnnxCrossEncoder(folder),
        "onnx-cpu-int8": lambda: OnnxCrossEncoder(folder, "model.int8.onnx"),
    }
    results, reference, base_scores = {}, None, None
    for name, build in builders.items():
        model = build()
        if mode == "timing":
            results[name] = {
                "ms_back_to_back": time_model(model, tasks[2], depth, 0, BACK_TO_BACK),
                "ms_paused_1s": time_model(model, tasks[2], depth, 1.0, PAUSED),
            }
        else:
            scored = [t.score_candidates(model) for t in tasks]
            ranked = [blend(t.candidates, scores, depth, weight) for t, scores in zip(tasks, scored)]
            reference, base_scores = reference or ranked, base_scores or scored
            results[name] = {
                "same_top10_order_as_pytorch": round(float(np.mean(np.concatenate(
                    [(a[:, :10] == b[:, :10]).all(axis=1) for a, b in zip(reference, ranked)]))), 4),
                "same_first_result": round(float(np.mean(np.concatenate(
                    [a[:, 0] == b[:, 0] for a, b in zip(reference, ranked)]))), 4),
                "largest_score_difference": round(float(max(
                    np.abs(a - b).max() for a, b in zip(base_scores, scored))), 4),
            }
        print(name, results[name], flush=True)
        del model
    save(f"rerank_onnx_{mode}", {**config, "machine_before": machine_before}, results)


if __name__ == "__main__":
    main(sys.argv[1])
