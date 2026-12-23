"""Compare ways to search the arXiv vectors: speed against agreement with exact search.

Usage: compare_vector_search.py 500000

Agreement@k is the share of the true k nearest vectors that a method returns. It measures what
the index loses, not whether results are relevant.
"""

from __future__ import annotations

import sys
import time

import faiss
import numpy as np
import torch
from latency import query_texts

from neuroindex.evaluation.metrics import latency_summary
from neuroindex.evaluation.quiet import require_quiet
from neuroindex.evaluation.record import save
from neuroindex.retrieval.dense import Encoder
from neuroindex.retrieval.embed import ARXIV_CHUNK, load_embeddings

DEPTH, WARMUP = 100, 100


def timed(search, queries: np.ndarray, truth: np.ndarray | None) -> tuple[dict, np.ndarray]:
    times, found = [], []
    for query in queries:
        began = time.perf_counter()
        ids = search(query[None, :])
        times.append((time.perf_counter() - began) * 1000)
        found.append(ids[0])
    found = np.array(found)
    out = latency_summary(times[WARMUP:])
    if truth is not None:
        for k in (10, DEPTH):
            out[f"agreement@{k}"] = round(float(np.mean(
                [len(set(a[:k]) & set(b[:k])) / k for a, b in zip(found, truth)])), 4)
    return out, found


def main(size: int) -> None:
    machine_before = require_quiet()
    vectors = load_embeddings("arxiv", size, ARXIV_CHUNK)
    queries = Encoder().queries(query_texts()[:600])
    results = {}

    flat = faiss.IndexFlatIP(vectors.shape[1])
    flat.add(vectors)
    results["exact_cpu"], truth = timed(lambda q, flat=flat: flat.search(q, DEPTH)[1], queries, None)
    del flat

    for name, dtype in (("exact_gpu_fp32", torch.float32), ("exact_gpu_fp16", torch.float16)):
        matrix = torch.from_numpy(vectors).to("cuda", dtype)

        def gpu(q, matrix=matrix, dtype=dtype):
            scores = matrix @ torch.from_numpy(q[0]).to("cuda", dtype)
            return torch.topk(scores, DEPTH).indices.cpu().numpy()[None, :]

        results[name], _ = timed(gpu, queries, truth)
        results[name]["index_mb"] = round(matrix.nbytes / 1e6)
        del matrix, gpu
        torch.cuda.empty_cache()

    began = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 100
    hnsw.add(vectors)
    build = round(time.perf_counter() - began, 1)
    for ef in (100, 200, 400):
        hnsw.hnsw.efSearch = ef
        name = f"hnsw_ef{ef}"
        results[name], _ = timed(lambda q: hnsw.search(q, DEPTH)[1], queries, truth)
        results[name]["build_s"] = build
        results[name]["index_mb"] = round((vectors.nbytes + size * 32 * 2 * 4) / 1e6)
    save(f"vector_search_{size}", {"papers": size, "depth": DEPTH, "hnsw_M": 32, "machine_before": machine_before}, results)
    for name, r in results.items():
        print(f"{name:15}", {k: round(v, 4) for k, v in r.items()})


if __name__ == "__main__":
    main(int(sys.argv[1]))
