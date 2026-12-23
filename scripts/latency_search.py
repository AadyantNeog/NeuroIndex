"""Time the whole search a user sees, at 500,000 papers, with and without the reranker.

Pauses matter: an idle laptop GPU slows down, so back-to-back timings flatter the system.
"""

from __future__ import annotations

import time

import numpy as np
from latency import query_texts

from neuroindex.evaluation.metrics import latency_summary
from neuroindex.evaluation.quiet import require_quiet
from neuroindex.evaluation.record import save
from neuroindex.search import STAGES, SearchEngine

RUNS = ((0.0, 300), (1.0, 60), (5.0, 20))  # (pause in seconds, number of queries)

if __name__ == "__main__":
    machine_before = require_quiet()
    queries, results = query_texts(), {}
    np.random.default_rng(13).shuffle(queries)
    for rerank in (True, False):
        engine = SearchEngine.load(rerank=rerank)
        for query in queries[-50:]:
            engine.search(query)
        for pause, count in RUNS:
            rows = []
            for query in queries[:count]:
                time.sleep(pause)
                rows.append(engine.search(query)[1])
            name = f"{'rerank' if rerank else 'no_rerank'}_pause_{pause:g}s"
            results[name] = {s: latency_summary([r[s] for r in rows]) for s in STAGES}
            print(f"{name:20}", "  ".join(f"{s} {results[name][s]['p50']:.0f}/"
                                          f"{results[name][s]['p95']:.0f}" for s in STAGES),
                  "(p50/p95 ms)", flush=True)
        del engine
    save("latency_search_500000", {"runs": RUNS, "machine_before": machine_before}, results)
