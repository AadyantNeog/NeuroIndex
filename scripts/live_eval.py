"""Are live updates correct, and what do they cost?

  python scripts/live_eval.py agree   # 100,000 papers + 11,500 changes against a full rebuild
  python scripts/live_eval.py speed   # update and search times at 500,000 papers

Both work on a throwaway update file, never on the one the demo uses.
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
from latency import query_texts

from neuroindex.evaluation.metrics import latency_summary
from neuroindex.evaluation.quiet import require_quiet
from neuroindex.evaluation.record import ROOT, save
from neuroindex.ingest.arxiv import DB
from neuroindex.live.index import LiveIndex, average_length
from neuroindex.live.store import Paper, UpdateStore
from neuroindex.retrieval.bm25 import BM25Retriever
from neuroindex.retrieval.dense import DenseRetriever
from neuroindex.retrieval.engine import Engine
from neuroindex.search import SearchEngine

SCRATCH = ROOT / "data" / "live" / "evaluation.sqlite"


def open_live(size: int, search_on: str) -> LiveIndex:
    for path in SCRATCH.parent.glob("evaluation.sqlite*"):
        path.unlink()
    engine = Engine(size, search_on=search_on)
    return LiveIndex(engine, UpdateStore(SCRATCH, DB, size),
                     average_length(size, ROOT / "data" / "bm25" / f"arxiv_{size}"))


def papers(first: int, count: int) -> list[Paper]:
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT arxiv_id, title, abstract, search_text, categories, updated "
                       "FROM papers WHERE pos >= ? AND pos < ? ORDER BY pos",
                       (first, first + count)).fetchall()
    con.close()
    return [Paper(*row) for row in rows]


def agree() -> None:
    size, new, edited, deleted = 100_000, 10_000, 500, 1_000
    live, rng = open_live(size, "cuda"), random.Random(13)
    base = papers(0, size)
    chosen = rng.sample(range(size), edited + deleted)
    # An edit gives an existing paper a completely different text, the hardest case to get right.
    donors = papers(size + new, edited)
    edits = [Paper(base[i].arxiv_id, *list(vars(d).values())[1:])
             for i, d in zip(chosen[:edited], donors)]
    added = papers(size, new)
    for start in range(0, new, 500):
        live.upsert(added[start:start + 500])
    live.upsert(edits)
    gone = [base[i].arxiv_id for i in chosen[edited:]]
    live.delete(gone)

    replaced = {p.arxiv_id: p for p in edits}
    final = [replaced.get(p.arxiv_id, p) for p in [*base, *added] if p.arxiv_id not in set(gone)]
    texts = [p.search_text for p in final]
    config = live.config
    fresh_bm25 = BM25Retriever(**config["bm25"]).build(texts)
    fresh_dense = DenseRetriever(live.dense.encoder, live.dense.encoder.documents(texts), "cuda")
    queries, overlap = query_texts()[:1000], {"bm25": [], "dense": [], "hybrid": []}
    same_first, touched = [], 0
    updated_ids = {p.arxiv_id for p in [*added, *edits]}
    for query in queries:
        vector = live.dense.encoder.queries([query])
        ours = {"bm25": live.bm25.search([query], 100)[0], "dense": live.dense.search_vectors(vector, 100)[0]}
        theirs = {"bm25": fresh_bm25.search([query], 100)[0],
                  "dense": fresh_dense.search_vectors(vector, 100)[0]}
        ours["hybrid"] = live.merge(ours["bm25"], ours["dense"], 10)[0]
        theirs["hybrid"] = live.merge(theirs["bm25"], theirs["dense"], 10)[0]
        for name, shares in overlap.items():
            top = [p for p in ours[name][0][:10].tolist() if p >= 0]
            found = live.fetch(top)
            a = [found[p][0] for p in top]
            b = [final[p].arxiv_id for p in theirs[name][0][:10].tolist() if p >= 0]
            shares.append(len(set(a) & set(b)) / max(len(b), 1))
            if name == "hybrid":
                same_first.append(a[:1] == b[:1])
                touched += bool(set(b) & updated_ids)
                assert not set(a) & set(gone), "a deleted paper came back"
    result = {"papers": len(final), "changes": {"added": new, "edited": edited, "deleted": deleted},
              "queries": len(queries), "queries_with_an_updated_paper_in_top10": touched,
              "top10_same_as_rebuild": {k: round(float(np.mean(v)), 4) for k, v in overlap.items()},
              "same_first_result": round(float(np.mean(same_first)), 4), "counts": live.store.counts()}
    save("live_agreement", {"size": size}, result)
    print(json.dumps(result, indent=1))


def speed() -> None:
    machine_before = require_quiet()
    size = 500_000
    live = open_live(size, "hnsw")
    search, queries, results = SearchEngine(live, None), query_texts(), {}
    np.random.default_rng(13).shuffle(queries)
    # Every stored paper is already in the index, so copies under new ids stand in for new ones.
    copies = [Paper(f"copy-{i}", *list(vars(p).values())[1:])
              for i, p in enumerate(papers(0, 51_000))]
    used = 0
    for target in (0, 1_000, 10_000, 50_000):
        began = time.perf_counter()
        bulk = target - live.store.counts()["in_side_index"]
        for start in range(0, bulk, 1_000):
            count = min(1_000, bulk - start)
            live.upsert(copies[used:used + count])
            used += count
        bulk_seconds = time.perf_counter() - began
        for query in queries[-40:]:
            search.search(query)
        times = {"search": [], "add_one": [], "edit_one": [], "delete_one": []}
        for query in queries[:400]:
            times["search"].append(search.search(query)[1]["total"])
        for i in range(25):
            one = copies[50_500 + i]
            for name, action in (("add_one", lambda p=one: live.upsert([p])),
                                 ("edit_one", lambda p=one: live.upsert([p])),
                                 ("delete_one", lambda p=one: live.delete([p.arxiv_id]))):
                t = time.perf_counter()
                action()
                times[name].append((time.perf_counter() - t) * 1000)
        results[f"side_index_{target}"] = {
            **{k: {p: round(v, 1) for p, v in latency_summary(t).items()} for k, t in times.items()},
            "bulk_papers_per_second": round(bulk / bulk_seconds) if bulk > 0 else None}
        print(target, {k: (v["p50"], v["p95"]) for k, v in results[f"side_index_{target}"].items()
                       if isinstance(v, dict)}, "bulk/s",
              results[f"side_index_{target}"]["bulk_papers_per_second"], flush=True)
    began = time.perf_counter()
    LiveIndex(live.engine, UpdateStore(SCRATCH, DB, size), live.statistics.mean_length)
    results["reload_50000_seconds"] = round(time.perf_counter() - began, 1)
    results["file_mb"] = round(Path(SCRATCH).stat().st_size / 1e6)
    print("reload", results["reload_50000_seconds"], "s, file", results["file_mb"], "MB")
    save("live_speed", {"size": size, "machine_before": machine_before}, results)


if __name__ == "__main__":
    {"agree": agree, "speed": speed}[sys.argv[1]]()
