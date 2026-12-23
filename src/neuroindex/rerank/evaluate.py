"""Score a reranker on the benchmarks, on top of the fixed stage 1 hybrid search."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from neuroindex.evaluation import datasets as ds
from neuroindex.evaluation.metrics import per_query
from neuroindex.retrieval.base import to_run
from neuroindex.retrieval.bm25 import BM25Retriever
from neuroindex.retrieval.dense import DenseRetriever, Encoder
from neuroindex.retrieval.embed import embed_to_disk
from neuroindex.retrieval.fusion import rrf

ROOT = Path(__file__).resolve().parents[3]
DEPTH = 100


def hybrid_candidates(name: str, texts: list[str], queries: list[str], cache: Path) -> np.ndarray:
    if cache.exists():
        found = np.load(cache)
        if len(found) == len(queries):
            return found
    config = yaml.safe_load((ROOT / "configs" / "stage1.yaml").read_text())
    encoder = Encoder()
    bm25_ids, _ = BM25Retriever(**config["bm25"]).build(texts).search(queries, DEPTH)
    dense_ids, _ = DenseRetriever(encoder, embed_to_disk(name, texts, encoder)).search(queries, DEPTH)
    found, _ = rrf([bm25_ids, dense_ids], DEPTH, k=config["rrf"]["k"],
                   weights=[1.0, config["rrf"]["dense_weight"]])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, found)
    return found


class Task:
    """One benchmark split with its stage 1 candidates."""

    def __init__(self, name: str, split: str, final: bool = False) -> None:
        self.name = name
        self.corpus = ds.load_corpus(name)
        self.qs = ds.load_queries(name, split, final=final)
        self.qids = sorted(self.qs.queries)
        self.queries = [self.qs.queries[q] for q in self.qids]
        self.candidates = hybrid_candidates(
            name, self.corpus.texts, self.queries,
            ROOT / "data" / "rerank" / f"candidates_{name}_{split}.npy")

    def score_candidates(self, model, **options) -> np.ndarray:
        rows, cols = np.nonzero(self.candidates >= 0)
        flat = model.score([self.queries[r] for r in rows],
                           [self.corpus.texts[self.candidates[r, c]] for r, c in zip(rows, cols)], **options)
        scores = np.full(self.candidates.shape, -np.inf, dtype=np.float32)
        scores[rows, cols] = flat
        return scores

    def metrics(self, ranked: np.ndarray) -> dict[str, np.ndarray]:
        by_position = -np.broadcast_to(np.arange(ranked.shape[1]), ranked.shape)
        return per_query(self.qs.qrels, to_run(ranked, by_position, self.qids, self.corpus.doc_ids))
