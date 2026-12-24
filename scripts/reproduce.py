"""Rebuild every measured result in order. Stops at the first failure.

Downloads, embeddings and indexes are cached under data/, so a second run is much quicker.
The reranker steps need Ollama running with qwen3.5:4b, and take a few hours in total.
Latency steps refuse to run on a busy machine; close other programs first.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ("10000", "100000", "500000")

STEPS: list[list[str]] = [
    ["-m", "neuroindex.ingest.download"],
    ["-m", "neuroindex.ingest.arxiv"],
    ["scripts/benchmark.py", "tune"],
    ["scripts/benchmark.py", "test"],
    *[["scripts/index_arxiv.py", size] for size in SIZES],
    ["scripts/hnsw_effect.py", "500000"],
    ["scripts/compare_vector_search.py", "500000"],
    *[["scripts/latency.py", size] for size in SIZES],
    *[["scripts/latency.py", "500000", "--search", search, "--pause", pause]
      for search in ("cpu", "cuda", "hnsw") for pause in ("0", "1")],
    ["scripts/latency.py", "500000", "--encode", "cpu", "--pause", "1"],
    ["scripts/rerank_baseline.py"],
    ["-m", "neuroindex.rerank.synthetic"],
    ["-m", "neuroindex.rerank.mine"],
    ["-m", "neuroindex.rerank.distill", "check"],
    ["-m", "neuroindex.rerank.distill", "score"],
    ["scripts/rerank_tune.py", "untuned", "base-lr2e-5-ep1", "wrapped-lr2e-5-ep2",
     "wrapped-lr5e-5-ep2", "distill-lr5e-5-ep2", "distill-lr1e-4-ep3"],
    ["scripts/rerank_tune.py", "choose"],
    ["scripts/rerank_test.py"],
    ["scripts/label.py", "score", "10000"],
    ["scripts/label.py", "score", "500000", "--rerank"],
    ["scripts/label_robustness.py", "10000"],
    ["scripts/label_robustness.py", "500000", "--rerank"],
    ["-m", "neuroindex.rerank.export"],
    ["scripts/rerank_parity.py", "parity"],
    ["scripts/rerank_parity.py", "timing"],
    ["scripts/latency_search.py"],
    ["scripts/compression.py", "dev"],
    ["scripts/compression.py", "test"],
    ["scripts/compression.py", "scale"],
    ["scripts/compression.py", "sweep"],
    ["scripts/compression_plot.py"],
    ["scripts/live_eval.py", "agree"],
    ["scripts/live_eval.py", "speed"],
    ["scripts/verify_baseline.py"],
    ["scripts/verify_tune.py", "plain", "evidence", "evidence-hard"],
    ["scripts/verify_tune.py", "choose"],
    ["scripts/verify_test.py"],
    ["scripts/verify_shortcut.py"],
    # The judged sentences, labels and false sentences are in eval_sets/, so they are not redrawn.
    ["scripts/answer_eval.py", "generate"],
    ["scripts/answer_eval.py", "score"],
    ["-m", "neuroindex.verify.synthetic", "--papers", "1500"],
    ["scripts/verify_retrain.py", "baseline"],
    ["scripts/verify_retrain.py", "train", "13", "14"],
    # Scoring the fresh test needs the saved answers in data/answers, which are not in git.
    ["-m", "pytest", "-q"],
]
# A step is skipped when its output exists, because it refuses to overwrite it.
SKIP_IF = {"neuroindex.ingest.arxiv": ROOT / "data" / "arxiv.sqlite",
           "scripts/rerank_test.py": ROOT / "results" / "rerank_test.json",
           "scripts/verify_test.py": ROOT / "results" / "verify_test.json",
           "scripts/compression.py test": ROOT / "results" / "compression_test.json"}


def main() -> None:
    for number, step in enumerate(STEPS, 1):
        key = " ".join(step[-2:]) if step[0] == "scripts/compression.py" else step[-1]
        if key in SKIP_IF and SKIP_IF[key].exists():
            print(f"[{number}/{len(STEPS)}] {key}: output exists, skipping")
            continue
        print(f"\n[{number}/{len(STEPS)}] {' '.join(step)}", flush=True)
        began = time.perf_counter()
        subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
        print(f"    done in {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
