"""Turn queries into training groups: one relevant paper plus hard negatives.

A hard negative is a paper the search engine ranked highly but that is not the answer. Random
papers would be too easy: telling robotics from cryptography teaches the reranker nothing.

The danger is false negatives: a highly ranked "wrong" paper may be just as good an answer.
Two guards: skip the very top ranks, and drop papers nearly identical in meaning to the
right one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from neuroindex.evaluation import datasets as ds
from neuroindex.ingest.arxiv import load_texts
from neuroindex.rerank.synthetic import LAST, OUT, STYLES
from neuroindex.retrieval.bm25 import BM25Retriever
from neuroindex.retrieval.dense import DenseRetriever, Encoder
from neuroindex.retrieval.embed import ARXIV_CHUNK, embed_to_disk, load_embeddings
from neuroindex.retrieval.fusion import rrf

ROOT = Path(__file__).resolve().parents[3]
GROUPS = ROOT / "data" / "rerank" / "groups.jsonl"
DEPTH, SKIP_TOP, KEEP, MAX_SIMILARITY = 100, 3, 30, 0.85


def pick_negatives(ranked: np.ndarray, positives: set[int], blocked: set[int],
                   vectors: np.ndarray, skip_top: int = SKIP_TOP) -> list[int]:
    """Hard negatives in rank order. `blocked` holds documents judged for dev or test queries,
    which must never appear in training, not even as negatives."""
    answers = vectors[sorted(positives)]
    out = []
    for rank, doc in enumerate(ranked.tolist()):
        if doc < 0 or rank < skip_top or doc in positives or doc in blocked:
            continue
        if float((answers @ vectors[doc]).max()) > MAX_SIMILARITY:
            continue
        out.append(doc)
    return out[:KEEP]


def search(queries: list[str], bm25: BM25Retriever, dense: DenseRetriever, config) -> np.ndarray:
    lists = [bm25.search(queries, DEPTH)[0], dense.search(queries, DEPTH)[0]]
    return rrf(lists, DEPTH, k=config["rrf"]["k"],
               weights=[1.0, config["rrf"]["dense_weight"]])[0]


def arxiv_groups(encoder: Encoder, config) -> tuple[list[dict], dict]:
    _, texts = load_texts(LAST)
    vectors = load_embeddings("arxiv", LAST, ARXIV_CHUNK)
    bm25 = BM25Retriever.load(ROOT / "data" / "bm25" / f"arxiv_{LAST}")
    dense = DenseRetriever(encoder, vectors, "cuda")
    rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
    items = [(r["pos"], s, r["queries"][s]) for r in rows for s in STYLES if s in r["queries"]]
    ranked = search([q for _, _, q in items], bm25, dense, config)
    groups, lost = [], 0
    for (pos, style, query), found in zip(items, ranked):
        if pos not in found:  # too vague to lead back to its own paper: probably a bad query
            lost += 1
            continue
        blocked = set(range(10_000))  # the arXiv question set is scored on these papers
        negatives = pick_negatives(found, {pos}, blocked, vectors)
        if len(negatives) >= 8:
            groups.append({"source": f"arxiv-{style}", "paper": pos, "query": query,
                           "positives": [texts[pos]], "negatives": [texts[d] for d in negatives]})
    return groups, {"queries": len(items), "not_found_in_top_100": lost, "kept": len(groups)}


def scifact_groups(encoder: Encoder, config) -> tuple[list[dict], dict]:
    corpus = ds.load_corpus("scifact")
    position = {d: i for i, d in enumerate(corpus.doc_ids)}
    train = ds.load_queries("scifact", "train")
    _, qrels, _ = ds._load_all("scifact")
    splits = ds.load_splits()["scifact"]
    held = {position[d] for s in ("dev", "test") for q in splits[s] for d in qrels[q]}
    vectors = embed_to_disk("scifact", corpus.texts, encoder)
    ids = [q for q in train.queries if not {position[d] for d in train.qrels[q]} & held]
    ranked = search([train.queries[q] for q in ids],
                    BM25Retriever(**config["bm25"]).build(corpus.texts),
                    DenseRetriever(encoder, vectors), config)
    groups = []
    for qid, found in zip(ids, ranked):
        positives = {position[d] for d in train.qrels[qid]}
        # SciFact is labelled by people, so its top-ranked wrong answers are safe to use.
        negatives = pick_negatives(found, positives, held, vectors, skip_top=0)
        groups.append({"source": "scifact", "paper": min(positives), "query": train.queries[qid],
                       "positives": [corpus.texts[p] for p in sorted(positives)],
                       "negatives": [corpus.texts[d] for d in negatives]})
    return groups, {"train_queries": len(train.queries), "kept": len(groups)}


def main() -> None:
    config = yaml.safe_load((ROOT / "configs" / "stage1.yaml").read_text())
    encoder = Encoder()
    arxiv, arxiv_stats = arxiv_groups(encoder, config)
    scifact, scifact_stats = scifact_groups(encoder, config)
    with open(GROUPS, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(group) + "\n" for group in arxiv + scifact)
    stats = {"arxiv": arxiv_stats, "scifact": scifact_stats, "skip_top": SKIP_TOP,
             "max_similarity": MAX_SIMILARITY}
    (ROOT / "results" / "rerank_training_data.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
