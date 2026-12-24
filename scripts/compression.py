"""What do smaller embeddings cost in search quality?

  python scripts/compression.py dev     # how long a shortlist does rescoring need? dev splits
  python scripts/compression.py test    # quality on the benchmark test splits, read once
  python scripts/compression.py sweep   # longer shortlists at 500,000 papers
  python scripts/compression.py scale   # recall, memory and speed at 500,000 arXiv papers
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import yaml
from latency import query_texts

from neuroindex.evaluation import datasets as ds
from neuroindex.evaluation.metrics import latency_summary, paired_bootstrap, per_query
from neuroindex.evaluation.quiet import require_quiet
from neuroindex.evaluation.record import ROOT, save
from neuroindex.retrieval.base import to_run
from neuroindex.retrieval.bm25 import BM25Retriever
from neuroindex.retrieval.compressed import METHODS, CompressedRetriever, Int8
from neuroindex.retrieval.dense import Encoder
from neuroindex.retrieval.embed import ARXIV_CHUNK, embed_to_disk, load_embeddings
from neuroindex.retrieval.fusion import rrf

DEPTH, MULTIPLIERS, TOLERANCE = 100, (2, 4, 10, 20), 0.002
CHOICE = ROOT / "configs" / "stage3.yaml"
ARXIV_PAPERS = 3_224_635  # rows in the arXiv snapshot, for the size estimate


class Bench:
    def __init__(self, name: str, split: str, encoder: Encoder, final: bool = False) -> None:
        config = yaml.safe_load((ROOT / "configs" / "stage1.yaml").read_text())
        corpus, self.qs = ds.load_corpus(name), ds.load_queries(name, split, final=final)
        self.fuse, self.doc_ids, self.qids = config["rrf"], corpus.doc_ids, sorted(self.qs.queries)
        texts = [self.qs.queries[q] for q in self.qids]
        self.vectors, self.queries = embed_to_disk(name, corpus.texts, encoder), encoder.queries(texts)
        self.bm25, _ = BM25Retriever(**config["bm25"]).build(corpus.texts).search(texts, DEPTH)

    def score(self, method, multiplier: int) -> dict[str, np.ndarray]:
        retriever = CompressedRetriever(method, self.vectors, multiplier)
        ids, scores = retriever.search_vectors(self.queries, DEPTH)
        merged = rrf([self.bm25, ids], DEPTH, k=self.fuse["k"],
                     weights=[1.0, self.fuse["dense_weight"]])
        return {name: per_query(self.qs.qrels, to_run(*run, self.qids, self.doc_ids))["nDCG@10"]
                for name, run in (("dense", (ids, scores)), ("hybrid", merged))}


def dev() -> None:
    encoder = Encoder()
    benches, table, chosen = [Bench(n, "dev", encoder) for n in ds.NAMES], {}, {}
    for method in METHODS:
        options = {}
        for multiplier in MULTIPLIERS if method.rescore else (1,):
            options[multiplier] = round(float(np.mean(
                [b.score(method, multiplier)["dense"].mean() for b in benches])), 4)
        floor = max(options.values()) - TOLERANCE  # the shortest list that is about as good
        chosen[method.name] = min(m for m, v in options.items() if v >= floor)
        table[method.name] = options
        print(f"{method.name:18} {options} -> {chosen[method.name]}", flush=True)
    CHOICE.write_text("# Chosen on dev splits by scripts/compression.py dev. Do not edit by hand.\n"
                      + yaml.safe_dump({"shortlist_multiplier": chosen}, sort_keys=False))
    save("compression_dev", {"depth": DEPTH}, table)


def test() -> None:
    if (ROOT / "results" / "compression_test.json").exists():
        sys.exit("compression_test.json exists. The test splits are read once.")
    chosen = yaml.safe_load(CHOICE.read_text())["shortlist_multiplier"]
    encoder, results = Encoder(), {}
    for name in ds.NAMES:
        bench = Bench(name, "test", encoder, final=True)
        scores = {m.name: bench.score(m, chosen[m.name]) for m in METHODS}
        results[name] = {method: {kind: {
            "ndcg10": round(float(values.mean()), 4),
            "change": paired_bootstrap(scores["float32"][kind], values)}
            for kind, values in by_kind.items()} for method, by_kind in scores.items()}
        print(f"\n{name}")
        for method, r in results[name].items():
            print(f"  {method:18}", "  ".join(
                f"{k} {v['ndcg10']:.3f} ({v['change']['diff']:+.3f} [{v['change']['low']:+.3f}, "
                f"{v['change']['high']:+.3f}])" for k, v in r.items()), flush=True)
    save("compression_test", chosen, results)


def scale() -> None:
    machine_before = require_quiet()
    size, folder = 500_000, ROOT / "data" / "compressed"
    chosen = yaml.safe_load(CHOICE.read_text())["shortlist_multiplier"]
    folder.mkdir(exist_ok=True)
    files = {"float32": folder / f"float32_{size}.npy", "int8": folder / f"int8_{size}.npy"}
    if not all(p.exists() for p in files.values()):
        vectors = load_embeddings("arxiv", size, ARXIV_CHUNK)
        np.save(files["float32"], vectors)
        np.save(files["int8"], Int8(vectors).encode(vectors))
        del vectors
    vectors = np.load(files["float32"], mmap_mode="r")
    codes = np.load(files["int8"], mmap_mode="r")
    queries, results, truth = Encoder().queries(query_texts()[:400]), {}, None
    for method in METHODS:
        retriever = CompressedRetriever(method, vectors, chosen[method.name], int8_codes=codes)
        times, found = [], []
        for i, query in enumerate(queries):
            began = time.perf_counter()
            ids, _ = retriever.search_vectors(query[None, :], DEPTH)
            if i >= 50:
                times.append((time.perf_counter() - began) * 1000)
            found.append(ids[0])
        truth = truth or found
        recall = {f"recall@{k}": round(float(np.mean(
            [len(set(a[:k].tolist()) & set(b[:k].tolist())) / k for a, b in zip(truth, found)])), 4)
            for k in (10, DEPTH)}
        results[method.name] = {
            **recall, "memory_mb": round(method.memory_bytes() * size / 1e6, 1),
            "disk_mb": round(method.disk_bytes() * size / 1e6, 1),
            "all_arxiv_memory_mb": round(method.memory_bytes() * ARXIV_PAPERS / 1e6),
            "ms": {k: round(v, 1) for k, v in latency_summary(times).items()}}
        print(f"{method.name:18}", json.dumps(results[method.name]), flush=True)
        del retriever
    save("compression_scale", {"size": size, "multiplier": chosen,
                               "machine_before": machine_before}, results)


def sweep() -> None:
    """The dev splits have at most 64,000 papers. Does their shortlist length suit 500,000?"""
    machine_before = require_quiet()
    folder = ROOT / "data" / "compressed"
    vectors = np.load(folder / "float32_500000.npy", mmap_mode="r")
    codes = np.load(folder / "int8_500000.npy", mmap_mode="r")
    queries = Encoder().queries(query_texts()[:400])
    exact = CompressedRetriever(METHODS[0], vectors)
    truth = exact.search_vectors(queries, DEPTH)[0]
    del exact
    retriever, results = CompressedRetriever(METHODS[5], vectors, int8_codes=codes), {}
    for multiplier in (4, 10, 20, 40, 80):
        retriever.multiplier, times, found = multiplier, [], []
        for i, query in enumerate(queries):
            began = time.perf_counter()
            ids, _ = retriever.search_vectors(query[None, :], DEPTH)
            if i >= 50:
                times.append((time.perf_counter() - began) * 1000)
            found.append(ids[0])
        results[multiplier] = {"shortlist": multiplier * DEPTH, **{
            f"recall@{k}": round(float(np.mean([len(set(a[:k].tolist()) & set(b[:k].tolist())) / k
                                               for a, b in zip(truth, found)])), 4)
            for k in (10, DEPTH)}, "ms": {k: round(v, 1) for k, v in latency_summary(times).items()}}
        print(json.dumps(results[multiplier]), flush=True)
    save("compression_sweep", {"method": METHODS[5].name, "machine_before": machine_before}, results)


if __name__ == "__main__":
    {"dev": dev, "test": test, "scale": scale, "sweep": sweep}[sys.argv[1]]()
