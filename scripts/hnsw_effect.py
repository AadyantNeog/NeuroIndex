"""How much does approximate search change the final hybrid top 10? Usage: hnsw_effect.py SIZE"""

import sys

import numpy as np
from latency import query_texts

from neuroindex.evaluation.record import save
from neuroindex.retrieval.dense import HNSWRetriever
from neuroindex.retrieval.engine import Engine

if __name__ == "__main__":
    size = int(sys.argv[1])
    queries = query_texts()[:1000]
    engine = Engine(size, search_on="hnsw")
    approx = engine.rank_all(queries, 10)["hybrid"]
    exact = Engine(size, search_on="cuda").rank_all(queries, 10)["hybrid"]
    overlap = np.array([len(set(a) & set(b)) / 10 for a, b in zip(exact, approx)])
    out = {"queries": len(queries), "top10_overlap": round(float(overlap.mean()), 4),
           "queries_with_identical_top10_set": round(float((overlap == 1).mean()), 4),
           "same_first_result": round(float((exact[:, 0] == approx[:, 0]).mean()), 4)}
    save(f"hnsw_effect_{size}", {"papers": size, "ef_search": HNSWRetriever.EF_SEARCH}, out)
    print(out)
