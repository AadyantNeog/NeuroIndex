"""Time each retrieval stage, one query at a time. Example:

  python scripts/latency.py 500000 --search hnsw --pause 1

Definition used throughout the project: one user, warm process, wall-clock time from query
text to merged top 10, including query embedding and excluding reranking and generation.

Other programs can inflate p95 several times over, so the run is repeated and the repeat with
the median total p95 is reported (not the best one). All repeats and the background CPU load
are saved, so a noisy measurement is visible as such.

--pause waits between queries, like a real person. It matters: hardware slows down when idle,
so back-to-back timings alone can look far better than what a user would see.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from neuroindex.evaluation import datasets as ds
from neuroindex.evaluation.metrics import latency_summary
from neuroindex.evaluation.quiet import require_quiet
from neuroindex.evaluation.record import save
from neuroindex.retrieval.engine import Engine

ROOT = Path(__file__).resolve().parents[1]
WARMUP, N, REPEATS = 100, 1000, 3
N_PAUSED = 60


def query_texts() -> list[str]:
    """Realistic query wording only. No relevance labels are read or used here."""
    lit, _, _ = ds._load_all("litsearch")
    sci = ds.load_queries("scifact", "train").queries
    return (list(lit.values()) + list(sci.values()))[: WARMUP + N]


STAGES = ("embed", "dense", "bm25", "merge", "total")


def one_pass(engine: Engine, queries: list[str], warmup: int, pause: float) -> dict[str, dict]:
    bm25, dense, depth = engine.bm25, engine.dense, engine.config["depth"]
    times: dict[str, list[float]] = {s: [] for s in STAGES}
    for i, query in enumerate(queries):
        if pause and i >= warmup:
            time.sleep(pause)
        t0 = time.perf_counter()
        vector = dense.encoder.queries([query])
        t1 = time.perf_counter()
        dense_ids, _ = dense.search_vectors(vector, depth)
        t2 = time.perf_counter()
        bm25_ids, _ = bm25.search([query], depth)
        t3 = time.perf_counter()
        engine.merge(bm25_ids, dense_ids, 10)
        t4 = time.perf_counter()
        if i >= warmup:
            for stage, seconds in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                times[stage].append(seconds * 1000)
    return {s: latency_summary(v) for s, v in times.items()}


def main(size: int, device: str, search_on: str, pause: float) -> None:
    machine_before = require_quiet()
    engine = Engine(size, device, search_on)
    queries = query_texts()
    np.random.default_rng(13).shuffle(queries)

    if pause:  # fewer queries, because the waiting dominates the run time
        queries = queries[:20 + N_PAUSED]
    warmup = 20 if pause else WARMUP
    repeats = [one_pass(engine, queries, warmup, pause) for _ in range(1 if pause else REPEATS)]
    repeats.sort(key=lambda r: r["total"]["p95"])
    out = dict(repeats[len(repeats) // 2])
    out["total_p95_each_repeat"] = [round(r["total"]["p95"], 2) for r in repeats]
    out["machine_before"] = machine_before
    save(f"latency_{size}_encode-{device}_search-{search_on}"
         + (f"_pause-{pause:g}s" if pause else ""), {**engine.config, "papers": size, "query_encoder": device,
          "vector_search": search_on, "pause_s": pause}, out)
    print(f"{size:,} papers, encode on {device}, search on {search_on}, pause {pause:g} s, "
          f"machine before {machine_before}, total p95 per repeat {out['total_p95_each_repeat']}")
    for stage in STAGES:
        print(f"  {stage:6} p50 {out[stage]['p50']:7.2f}  p95 {out[stage]['p95']:7.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int)
    parser.add_argument("--encode", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--search", choices=("hnsw", "cuda", "cpu"), default="hnsw")
    parser.add_argument("--pause", type=float, default=0.0)
    args = parser.parse_args()
    main(args.size, args.encode, args.search, args.pause)
