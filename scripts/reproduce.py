"""Rebuild every measured result in order. Stops at the first failure.

Downloads, embeddings and indexes are cached under data/, so a second run is much quicker.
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
    ["scripts/label.py", "score", "10000"],
    ["scripts/hnsw_effect.py", "500000"],
    ["scripts/compare_vector_search.py", "500000"],
    *[["scripts/latency.py", size] for size in SIZES],
    *[["scripts/latency.py", "500000", "--search", search, "--pause", pause]
      for search in ("cpu", "cuda", "hnsw") for pause in ("0", "1")],
    ["scripts/latency.py", "500000", "--encode", "cpu", "--pause", "1"],
    ["-m", "pytest", "-q"],
]


def main() -> None:
    for number, step in enumerate(STEPS, 1):
        if step[-1] == "neuroindex.ingest.arxiv" and (ROOT / "data" / "arxiv.sqlite").exists():
            print(f"[{number}/{len(STEPS)}] arXiv database already built, skipping")
            continue
        print(f"\n[{number}/{len(STEPS)}] {' '.join(step)}", flush=True)
        began = time.perf_counter()
        subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
        print(f"    done in {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
