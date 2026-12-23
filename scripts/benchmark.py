"""Score BM25, dense and hybrid search on public benchmarks.

  python scripts/benchmark.py tune    # choose settings on dev splits, write configs/stage1.yaml
  python scripts/benchmark.py test    # final numbers with those settings
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import yaml

from neuroindex.evaluation import datasets as ds
from neuroindex.evaluation.metrics import paired_bootstrap, per_query
from neuroindex.evaluation.record import save
from neuroindex.retrieval.base import to_run
from neuroindex.retrieval.bm25 import BM25Retriever
from neuroindex.retrieval.dense import DenseRetriever, Encoder
from neuroindex.retrieval.embed import embed_to_disk
from neuroindex.retrieval.fusion import rrf

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml"
DEPTH = 100  # candidates each system passes to fusion
ANSERINI = (0.9, 0.4)  # BM25 settings behind the published reference scores
PLAIN_RRF = (60, 1.0)  # the usual default: k=60, equal weights
BM25_GRID = list(itertools.product((0.9, 1.2, 1.5, 2.0), (0.4, 0.6, 0.75, 0.9)))
RRF_GRID = list(itertools.product((10, 30, 60, 100), (0.5, 1.0, 2.0, 3.0)))


class Bench:
    """One benchmark split, with everything that settings do not change computed once."""

    def __init__(self, name: str, split: str, encoder: Encoder, final: bool = False) -> None:
        self.corpus = ds.load_corpus(name)
        self.qs = ds.load_queries(name, split, final=final)
        self.qids = sorted(self.qs.queries)
        self.texts = [self.qs.queries[q] for q in self.qids]
        self.base = BM25Retriever(*ANSERINI).build(self.corpus.texts)
        vectors = embed_to_disk(name, self.corpus.texts, encoder)
        self.dense = DenseRetriever(encoder, vectors).search(self.texts, DEPTH)

    def bm25(self, params: tuple[float, float]):
        return self.base.with_params(*params).search(self.texts, DEPTH)

    def hybrid(self, bm25_ids: np.ndarray, params: tuple[float, float]):
        k, dense_weight = params
        return rrf([bm25_ids, self.dense[0]], DEPTH, k=k, weights=[1.0, dense_weight])

    def score(self, ranked) -> dict[str, np.ndarray]:
        return per_query(self.qs.qrels, to_run(*ranked, self.qids, self.corpus.doc_ids))


def means(scores: dict[str, np.ndarray]) -> dict[str, float]:
    return {name: round(float(values.mean()), 4) for name, values in scores.items()}


def tune(encoder: Encoder) -> None:
    benches = [Bench(name, "dev", encoder) for name in ds.NAMES]

    def ndcg(ranked_per_bench) -> list[float]:
        return [float(b.score(r)["nDCG@10"].mean()) for b, r in zip(benches, ranked_per_bench)]

    # One setting for all benchmarks, chosen on their unweighted average, because the arXiv
    # index has no tuning labels of its own and must inherit a setting that generalises.
    bm25_table = {p: ndcg([b.bm25(p) for b in benches]) for p in BM25_GRID}
    bm25_best = max(bm25_table, key=lambda p: np.mean(bm25_table[p]))
    bm25_ids = [b.bm25(bm25_best)[0] for b in benches]
    rrf_table = {p: ndcg([b.hybrid(i, p) for b, i in zip(benches, bm25_ids)]) for p in RRF_GRID}
    rrf_best = max(rrf_table, key=lambda p: np.mean(rrf_table[p]))
    dense = ndcg([b.dense for b in benches])

    CONFIG.write_text(
        "# Chosen on dev splits by scripts/benchmark.py tune. Do not edit by hand.\n"
        + yaml.safe_dump({"bm25": {"k1": bm25_best[0], "b": bm25_best[1]},
                          "rrf": {"k": rrf_best[0], "dense_weight": rrf_best[1]},
                          "depth": DEPTH}, sort_keys=False))

    def rows(table):
        return [{"params": list(p), "ndcg10": [round(x, 4) for x in v],
                 "mean": round(float(np.mean(v)), 4)}
                for p, v in sorted(table.items(), key=lambda kv: -np.mean(kv[1]))]

    save("benchmark_dev", {"datasets": list(ds.NAMES), "depth": DEPTH},
         {"dense_ndcg10": [round(x, 4) for x in dense], "bm25": rows(bm25_table),
          "rrf": rows(rrf_table)})
    print("dev nDCG@10 for", ds.NAMES)
    print("dense      ", [round(x, 4) for x in dense])
    for label, table in (("bm25", rows(bm25_table)), ("rrf", rows(rrf_table))):
        for row in table[:3] + table[-1:]:
            print(label, row)


def test(encoder: Encoder) -> None:
    config = yaml.safe_load(CONFIG.read_text())
    tuned_bm25 = (config["bm25"]["k1"], config["bm25"]["b"])
    tuned_rrf = (config["rrf"]["k"], config["rrf"]["dense_weight"])
    results = {}
    for name in ds.NAMES:
        bench = Bench(name, "test", encoder, final=True)
        default, tuned = bench.bm25(ANSERINI), bench.bm25(tuned_bm25)
        scores = {
            "bm25_anserini_settings": bench.score(default),
            "bm25": bench.score(tuned),
            "dense": bench.score(bench.dense),
            "hybrid_plain_rrf": bench.score(bench.hybrid(tuned[0], PLAIN_RRF)),
            "hybrid": bench.score(bench.hybrid(tuned[0], tuned_rrf)),
        }
        results[name] = {
            "queries": len(bench.qids), "documents": len(bench.corpus.doc_ids),
            "systems": {system: means(s) for system, s in scores.items()},
            "ndcg10_change": {
                f"{b} vs {a}": paired_bootstrap(scores[a]["nDCG@10"], scores[b]["nDCG@10"])
                for a, b in (("bm25", "dense"), ("bm25", "hybrid"), ("dense", "hybrid"),
                             ("hybrid_plain_rrf", "hybrid"))},
        }
        print(f"\n{name}: {len(bench.qids)} queries, {len(bench.corpus.doc_ids):,} documents")
        for system, s in results[name]["systems"].items():
            print(f"  {system:24}", s)
        for pair, t in results[name]["ndcg10_change"].items():
            print(f"  {pair:28} {t['diff']:+.4f} [{t['low']:+.4f}, {t['high']:+.4f}]")
    save("benchmark_test", config, results)


if __name__ == "__main__":
    {"tune": tune, "test": test}[sys.argv[1]](Encoder())
