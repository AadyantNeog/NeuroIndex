"""The full search path a user sees: embed, search, merge, rerank, fetch."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from neuroindex.rerank.cross_encoder import blend

if TYPE_CHECKING:
    from neuroindex.rerank.cross_encoder import CrossEncoder
    from neuroindex.retrieval.engine import Engine

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "arxiv.sqlite"
STAGES = ("embed", "vectors", "bm25", "merge", "fetch", "rerank", "total")


@dataclass(frozen=True)
class Result:
    rank: int
    arxiv_id: str
    title: str
    abstract: str
    categories: str
    updated: str
    search_rank: int  # position before reranking
    bm25_rank: int | None  # None: keyword search did not find it in its top 100
    dense_rank: int | None

    @property
    def url(self) -> str:
        return f"https://arxiv.org/abs/{self.arxiv_id}"


def rank_of(doc: int, ranking: np.ndarray) -> int | None:
    where = np.flatnonzero(ranking == doc)
    return int(where[0]) + 1 if len(where) else None


class SearchEngine:
    def __init__(self, engine: Engine, reranker: CrossEncoder | None, depth: int = 20,
                 weight: float | None = 2.0, db: Path = DB) -> None:
        self.engine, self.reranker = engine, reranker
        self.depth, self.weight = depth, weight
        # The web app calls from worker threads, one at a time.
        # A LiveIndex fetches papers itself, from the main database and the updates together.
        self.db = (None if hasattr(engine, "fetch")
                   else sqlite3.connect(db, check_same_thread=False))

    @classmethod
    def load(cls, size: int = 500_000, rerank: bool = True, live: bool = False) -> SearchEngine:
        """live adds the papers changed with scripts/update.py. Evaluations leave it off, so that
        their results do not depend on what someone has added."""
        from neuroindex.rerank.cross_encoder import CrossEncoder
        from neuroindex.retrieval.engine import Engine

        if not DB.exists():
            raise FileNotFoundError(f"No papers at {DB}. Build the data first: see the README.")
        engine = Engine(size)
        if live:
            from neuroindex.live.index import open_updates
            engine = open_updates(engine)
        if not rerank:
            return cls(engine, None)
        config = yaml.safe_load((ROOT / "configs" / "stage2.yaml").read_text())
        path = ROOT / "data" / "models" / config["model"]
        if not path.exists():
            raise FileNotFoundError(f"No trained reranker at {path}. See the README to train it, "
                                    "or search without reranking.")
        return cls(engine, CrossEncoder(path), config["depth"], config["weight"])

    def _papers(self, positions: list[int]) -> dict[int, tuple]:
        if hasattr(self.engine, "fetch"):  # a LiveIndex knows about added and edited papers
            return self.engine.fetch(positions)
        marks = ",".join("?" * len(positions))
        rows = self.db.execute("SELECT pos, arxiv_id, title, abstract, search_text, categories, "
                               f"updated FROM papers WHERE pos IN ({marks})", positions)
        return {row[0]: row[1:] for row in rows}

    def search(self, query: str, k: int = 10) -> tuple[list[Result], dict[str, float]]:
        """Return the top k papers and how long each stage took, in milliseconds."""
        if not query.strip():
            raise ValueError("The query is empty")
        if hasattr(self.engine, "refresh"):
            self.engine.refresh()
        marks = [time.perf_counter()]
        width = self.engine.config["depth"]
        vector = self.engine.dense.encoder.queries([query])
        marks.append(time.perf_counter())
        dense_ids, _ = self.engine.dense.search_vectors(vector, width)
        marks.append(time.perf_counter())
        bm25_ids, _ = self.engine.bm25.search([query], width)
        marks.append(time.perf_counter())
        merged, _ = self.engine.merge(bm25_ids, dense_ids, max(k, self.depth))
        found = merged[merged >= 0][None, :]
        marks.append(time.perf_counter())
        papers = self._papers(found[0].tolist())
        marks.append(time.perf_counter())
        ranked = found
        if self.reranker is not None and found.size:
            head = found[0, :self.depth].tolist()
            scores = self.reranker.score([query] * len(head), [papers[d][3] for d in head])
            ranked = blend(found, scores[None, :], self.depth, self.weight)
        marks.append(time.perf_counter())
        times = dict(zip(STAGES, (np.diff(marks) * 1000).tolist()))
        times["total"] = (marks[-1] - marks[0]) * 1000
        results = [
            Result(rank, *papers[doc][:3], *papers[doc][4:], rank_of(doc, found[0]),
                   rank_of(doc, bm25_ids[0]), rank_of(doc, dense_ids[0]))
            for rank, doc in enumerate(ranked[0, :k].tolist(), 1)
        ]
        return results, times
