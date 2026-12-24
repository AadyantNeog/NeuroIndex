"""Search the large main index and the small side index as if they were one.

The side index is append-only: a deleted or replaced paper stays in it but is hidden, and is dropped
at the next start. Every update makes a new snapshot and swaps it in at the end. A search reads the
snapshot once, so it sees an update fully or not at all, without locking readers.
"""

from __future__ import annotations

import json
import math
import threading
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from neuroindex.ingest.arxiv import DB, load_texts
from neuroindex.live.store import Paper, UpdateStore
from neuroindex.retrieval.bm25 import BM25Retriever

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Snapshot:
    positions: np.ndarray  # one per row of the side index, including hidden ones
    vectors: np.ndarray
    postings: dict[str, tuple[np.ndarray, np.ndarray]]  # word -> (rows, term weights)
    hidden: frozenset[int]  # positions in either index that must not be returned
    visible: np.ndarray  # which rows of the side index are not hidden


def average_length(size: int, folder: Path) -> float:
    """Mean words per paper in the main index. BM25 needs it, and the saved index lacks it."""
    cache = folder / "average_length.json"
    if not cache.exists():
        _, texts = load_texts(size)
        ids = BM25Retriever._new_tokenizer().tokenize(texts, update_vocab=True, return_as="ids",
                                                      show_progress=False)
        cache.write_text(json.dumps(sum(map(len, ids)) / len(ids)))
    return json.loads(cache.read_text())


class WordStatistics:
    """BM25 for new papers using the main index's word counts and average length.

    Scored on their own, new papers would get different weights for the same word, and their scores
    could not be compared with the main index's. The price is that word rarity is frozen until the
    main index is next rebuilt.
    """

    def __init__(self, bm25: BM25Retriever, mean_length: float) -> None:
        scores = bm25._index.scores
        self.k1, self.b, self.mean_length = bm25.k1, bm25.b, mean_length
        self.papers = scores["num_docs"]
        self.columns = bm25._tokenizer.get_vocab_dict()
        self.found_in = np.diff(scores["indptr"])
        self.tokenizer = BM25Retriever._new_tokenizer()
        self.names: dict[int, str] = {}
        self.lock = threading.Lock()

    def words(self, texts: Sequence[str]) -> list[list[str]]:
        with self.lock:  # the tokenizer grows its word list, so only one thread may use it
            ids = self.tokenizer.tokenize(list(texts), update_vocab=True, return_as="ids",
                                          show_progress=False)
            vocabulary = self.tokenizer.get_vocab_dict()
            if len(vocabulary) > len(self.names):
                self.names.update((number, word) for word, number in
                                  islice(vocabulary.items(), len(self.names), None))
            return [[self.names[i] for i in row if self.names[i]] for row in ids]

    def rarity(self, word: str, new_count: int) -> float:
        column = self.columns.get(word)
        # A word the main index has never seen is counted among the new papers instead.
        count = int(self.found_in[column]) if column is not None else new_count
        return math.log(1 + (self.papers - count + 0.5) / (count + 0.5))

    def term_weights(self, counts: np.ndarray, length: np.ndarray) -> np.ndarray:
        return counts / (self.k1 * (1 - self.b + self.b * length / self.mean_length) + counts)


def keep_visible(search, hidden: frozenset[int], k: int, limit: int):
    """Ask for more results until k are left after removing hidden papers."""
    want = min(limit, k + min(len(hidden), k)) if hidden else k
    while True:
        ids, scores = search(want)
        keep = [i for i, p in enumerate(ids.tolist()) if p >= 0 and p not in hidden]
        exhausted = want >= limit or (ids < 0).any()
        if len(keep) >= k or exhausted:
            return ids[keep[:k]], scores[keep[:k]]
        want = min(limit, want * 2)


def best_of(parts: list[tuple[np.ndarray, np.ndarray]], k: int) -> tuple[np.ndarray, np.ndarray]:
    ids = np.concatenate([p[0] for p in parts]).astype(np.int64)
    scores = np.concatenate([p[1] for p in parts]).astype(np.float32)
    order = np.lexsort((ids, -scores))[:k]
    out_ids, out_scores = np.full(k, -1, dtype=np.int64), np.zeros(k, dtype=np.float32)
    out_ids[:len(order)], out_scores[:len(order)] = ids[order], scores[order]
    return out_ids[None, :], out_scores[None, :]


class LiveIndex:
    """Drop-in replacement for Engine inside SearchEngine, plus upsert and delete."""

    def __init__(self, engine, store: UpdateStore, mean_length: float) -> None:
        self.engine, self.store = engine, store
        self.config, self.merge = engine.config, engine.merge
        self.statistics = WordStatistics(engine.bm25, mean_length)
        self.write_lock = threading.Lock()
        self.snapshot = self._load()
        # SearchEngine expects engine.dense and engine.bm25.
        self.dense = SimpleNamespace(encoder=engine.dense.encoder, search_vectors=self._dense)
        self.bm25 = SimpleNamespace(search=self._bm25)

    def _load(self) -> Snapshot:
        positions, texts, vectors, hidden = self.store.load()
        empty = Snapshot(np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32), {},
                         frozenset(hidden), np.empty(0, dtype=bool))
        return self._append(empty, positions, texts, vectors) if positions else empty

    def refresh(self) -> None:
        """Pick up changes that scripts/update.py made while this program was running."""
        with self.write_lock:
            if self.store.changed_elsewhere():
                self.snapshot = self._load()

    @property
    def size(self) -> int:
        return self.store.counts()["searchable"]

    def _append(self, old: Snapshot, positions: Sequence[int], texts: Sequence[str],
                vectors: np.ndarray, gone: Sequence[int] = ()) -> Snapshot:
        """A new snapshot with these papers added and the `gone` positions hidden."""
        first, rows, counts, sizes = len(old.positions), {}, {}, {}
        for row, words in enumerate(self.statistics.words(texts), start=first):
            for word, count in Counter(words).items():
                rows.setdefault(word, []).append(row)
                counts.setdefault(word, []).append(count)
                sizes.setdefault(word, []).append(len(words))
        postings = dict(old.postings)
        for word, found in rows.items():
            weights = self.statistics.term_weights(np.array(counts[word], dtype=np.float64),
                                                   np.array(sizes[word], dtype=np.float64))
            index = np.array(found, dtype=np.int32)
            if word in postings:
                index = np.concatenate([postings[word][0], index])
                weights = np.concatenate([postings[word][1], weights])
            postings[word] = (index, weights)
        every = np.concatenate([old.positions, np.array(positions, dtype=np.int64)])
        stacked = np.concatenate([old.vectors, vectors]) if first else vectors
        return self._hide(Snapshot(every, stacked, postings, old.hidden, old.visible), gone)

    @staticmethod
    def _hide(old: Snapshot, gone: Sequence[int]) -> Snapshot:
        hidden = old.hidden | frozenset(gone)
        visible = np.fromiter((p not in hidden for p in old.positions.tolist()), dtype=bool,
                              count=len(old.positions))
        return Snapshot(old.positions, old.vectors, old.postings, hidden, visible)

    def upsert(self, papers: Sequence[Paper]) -> dict[str, int]:
        """Add new papers and replace existing ones. Searchable as soon as this returns."""
        if not papers:
            return {"added": 0, "replaced": 0}
        texts = [p.search_text for p in papers]
        vectors = self.engine.dense.encoder.documents(texts)
        with self.write_lock:
            added, replaced = self.store.upsert(papers, vectors)
            self.snapshot = self._append(self.snapshot, added, texts, vectors, replaced)
        return {"added": len(added) - len(replaced), "replaced": len(replaced)}

    def delete(self, arxiv_ids: Sequence[str]) -> int:
        with self.write_lock:
            gone = self.store.delete(arxiv_ids)
            self.snapshot = self._hide(self.snapshot, gone)
        return len(gone)

    def fetch(self, positions: Sequence[int]) -> dict[int, tuple]:
        return self.store.fetch(positions)

    def _dense(self, vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        now = self.snapshot

        def main(want: int):
            ids, scores = self.engine.dense.search_vectors(vectors, want)
            return ids[0], scores[0]

        parts = [keep_visible(main, now.hidden, k, self.engine.size)]
        if now.visible.any():
            scores = now.vectors @ vectors[0]
            parts.append((now.positions[now.visible], scores[now.visible]))
        return best_of(parts, k)

    def _bm25(self, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        now = self.snapshot

        def main(want: int):
            ids, scores = self.engine.bm25.search(queries, want)
            return ids[0], scores[0]

        parts = [keep_visible(main, now.hidden, k, self.engine.size)]
        if now.visible.any():
            scores = np.zeros(len(now.positions))
            for word in self.statistics.words(queries)[0]:
                if word in now.postings:
                    rows, weights = now.postings[word]
                    scores[rows] += weights * self.statistics.rarity(word, len(rows))
            hit = np.flatnonzero((scores > 0) & now.visible)
            parts.append((now.positions[hit], scores[hit]))
        return best_of(parts, k)


def updates_path(size: int) -> Path:
    return ROOT / "data" / "live" / f"updates_{size}.sqlite"


def open_updates(engine) -> LiveIndex:
    store = UpdateStore(updates_path(engine.size), DB, engine.size)
    return LiveIndex(engine, store, average_length(engine.size,
                                                   ROOT / "data" / "bm25" / f"arxiv_{engine.size}"))
