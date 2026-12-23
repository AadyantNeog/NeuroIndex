"""Train the small reranker to copy a larger one.

Mined negatives have a flaw: one paper is called right and the rest wrong, though some "wrong" ones
answer the query just as well. A larger reranker (the teacher) instead gives every candidate a
graded score. The small model (the student) learns to spread its preference the same way.

  python -m neuroindex.rerank.distill check   # is the teacher any good? dev data
  python -m neuroindex.rerank.distill score   # teacher scores for the training queries, resumable
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from neuroindex.evaluation import datasets as ds
from neuroindex.evaluation.metrics import paired_bootstrap
from neuroindex.evaluation.record import save
from neuroindex.ingest.arxiv import load_texts
from neuroindex.rerank.cross_encoder import CrossEncoder, blend
from neuroindex.rerank.mine import search
from neuroindex.rerank.synthetic import LAST, OUT, STYLES

ROOT = Path(__file__).resolve().parents[3]
TEACHER = ROOT / "data" / "raw" / "reranker-teacher"
LISTS = ROOT / "data" / "rerank" / "teacher_lists.jsonl"
HEAD, TAIL, TAIL_TO, CHUNK = 10, 5, 50, 250  # every top-10 candidate plus 5 from ranks 11-50


def check() -> None:
    from neuroindex.rerank.evaluate import Task

    teacher, results = CrossEncoder(TEACHER), {}
    for name in ds.NAMES:
        task = Task(name, "dev")
        full, task.candidates = task.candidates, task.candidates[:, :20]
        began = time.perf_counter()
        scores = task.score_candidates(teacher, batch_size=32)
        rate = scores.size / (time.perf_counter() - began)
        base, row = task.metrics(full)["nDCG@10"], {}
        for label, weight in (("alone", None), ("blend_1", 1.0), ("blend_2", 2.0), ("blend_4", 4.0)):
            new = task.metrics(blend(full, scores, 20, weight))["nDCG@10"]
            t = paired_bootstrap(base, new)
            row[label] = {"ndcg10": round(float(new.mean()), 4),
                          "change": [round(t[k], 4) for k in ("diff", "low", "high")]}
        results[name] = {"hybrid": round(float(base.mean()), 4), "pairs_per_s": round(rate), **row}
        print(name, results[name], flush=True)
    save("rerank_teacher_dev", {"teacher": "bge-reranker-v2-m3", "depth": 20}, results)


def choose_candidates(ranked: np.ndarray, positive: set[int], blocked: set[int],
                      rng: random.Random) -> list[int]:
    """The answer, the head of the ranking, and a few from further down for contrast."""
    usable = [d for d in ranked.tolist() if d >= 0 and d not in blocked]
    head, tail = usable[:HEAD], usable[HEAD:TAIL_TO]
    picked = head + rng.sample(tail, min(TAIL, len(tail)))
    return list(dict.fromkeys([*sorted(positive), *picked]))


def training_lists() -> list[dict]:
    from neuroindex.retrieval.bm25 import BM25Retriever
    from neuroindex.retrieval.dense import DenseRetriever, Encoder
    from neuroindex.retrieval.embed import ARXIV_CHUNK, embed_to_disk, load_embeddings

    config = yaml.safe_load((ROOT / "configs" / "stage1.yaml").read_text())
    encoder, rng, out = Encoder(), random.Random(13), []
    rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
    items = [(r["pos"], s, r["queries"][s]) for r in rows for s in STYLES if s in r["queries"]]
    ranked = search([q for _, _, q in items],
                    BM25Retriever.load(ROOT / "data" / "bm25" / f"arxiv_{LAST}"),
                    DenseRetriever(encoder, load_embeddings("arxiv", LAST, ARXIV_CHUNK), "cuda"),
                    config)
    evaluation_papers = set(range(10_000))
    for (pos, style, query), found in zip(items, ranked):
        if pos in found:
            out.append({"source": f"arxiv-{style}", "query": query,
                        "docs": choose_candidates(found, {pos}, evaluation_papers, rng)})
    corpus, splits = ds.load_corpus("scifact"), ds.load_splits()["scifact"]
    position = {d: i for i, d in enumerate(corpus.doc_ids)}
    train = ds.load_queries("scifact", "train")
    _, qrels, _ = ds._load_all("scifact")
    held = {position[d] for s in ("dev", "test") for q in splits[s] for d in qrels[q]}
    gold = {q: {position[d] for d in train.qrels[q]} for q in train.queries}
    ids = [q for q in train.queries if not gold[q] & held]
    ranked = search([train.queries[q] for q in ids],
                    BM25Retriever(**config["bm25"]).build(corpus.texts),
                    DenseRetriever(encoder, embed_to_disk("scifact", corpus.texts, encoder)),
                    config)
    for qid, found in zip(ids, ranked):
        out.append({"source": "scifact", "query": train.queries[qid],
                    "docs": choose_candidates(found, gold[qid], held, rng)})
    rng.shuffle(out)  # so a partial run is still a fair sample
    return out


def texts_for(source: str, cache: dict[str, list[str]]) -> list[str]:
    key = "scifact" if source == "scifact" else "arxiv"
    if key not in cache:
        cache[key] = (ds.load_corpus("scifact").texts if key == "scifact" else load_texts(LAST)[1])
    return cache[key]


def score() -> None:
    lists, cache = training_lists(), {}
    torch.cuda.empty_cache()
    done = len(LISTS.read_text(encoding="utf-8").splitlines()) if LISTS.exists() else 0
    teacher, began = CrossEncoder(TEACHER), time.perf_counter()
    print(f"{len(lists)} queries, {sum(len(x['docs']) for x in lists)} pairs, {done} done",
          flush=True)
    for start in range(done, len(lists), CHUNK):
        part = lists[start:start + CHUNK]
        flat = teacher.score([x["query"] for x in part for _ in x["docs"]],
                             [texts_for(x["source"], cache)[d] for x in part for d in x["docs"]],
                             batch_size=32)  # 128 overflows 8 GB and crawls
        at, lines = 0, []
        for x in part:
            values = flat[at:at + len(x["docs"])]
            at += len(x["docs"])
            lines.append(json.dumps({**x, "scores": [round(float(v), 3) for v in values]}))
        with open(LISTS, "a", encoding="utf-8") as handle:  # whole chunks only, so resuming is safe
            handle.write("\n".join(lines) + "\n")
        if (start // CHUNK) % 4 == 0:
            rate = (start + len(part) - done) / (time.perf_counter() - began)
            print(f"{start + len(part)}/{len(lists)} at {rate:.1f} queries/s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    {"check": check, "score": score}[sys.argv[1]]()
