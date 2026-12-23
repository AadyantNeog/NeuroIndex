"""Keyword search.

BM25 rewards documents containing the query's rarer words. k1 controls how quickly repeated
words stop adding score; b controls how strongly long documents are penalised.
"""

from __future__ import annotations

import json
from pathlib import Path

import bm25s
import numpy as np
import Stemmer


class BM25Retriever:
    def __init__(self, k1: float = 0.9, b: float = 0.4) -> None:
        self.k1, self.b = k1, b
        self._tokenizer = self._new_tokenizer()
        self._index: bm25s.BM25 | None = None

    @staticmethod
    def _new_tokenizer() -> bm25s.tokenization.Tokenizer:
        return bm25s.tokenization.Tokenizer(stemmer=Stemmer.Stemmer("english"), stopwords="en")

    def build(self, texts: list[str]) -> BM25Retriever:
        ids = self._tokenizer.tokenize(texts, update_vocab=True, return_as="ids",
                                       show_progress=False)
        self._tokens = (ids, self._tokenizer.get_vocab_dict())
        return self._build_index()

    def _build_index(self) -> BM25Retriever:
        self._index = bm25s.BM25(method="lucene", k1=self.k1, b=self.b, backend="numba")
        self._index.index(self._tokens, show_progress=False)
        return self

    def with_params(self, k1: float, b: float) -> BM25Retriever:
        """Same corpus, new settings: lets a sweep tokenize only once."""
        other = BM25Retriever(k1, b)
        other._tokenizer, other._tokens = self._tokenizer, self._tokens
        return other._build_index()

    def search(self, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        tokens = self._tokenizer.tokenize(queries, update_vocab=False, return_as="ids",
                                          show_progress=False)
        k = min(k, self._index.scores["num_docs"])
        ids, scores = self._index.retrieve(tokens, k=k, show_progress=False, n_threads=0)
        # A zero score means no shared words. Dropping these stops fusion from crediting
        # documents that BM25 only returned as padding.
        return np.where(scores > 0, ids.astype(np.int64), -1), scores

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._index.save(str(path))
        self._tokenizer.save_vocab(str(path))
        (path / "settings.json").write_text(json.dumps({"k1": self.k1, "b": self.b}))

    @classmethod
    def load(cls, path: Path) -> BM25Retriever:
        self = cls(**json.loads((path / "settings.json").read_text()))
        self._index = bm25s.BM25.load(str(path), load_corpus=False)
        self._index.backend = "numba"
        self._tokenizer.load_vocab(str(path))
        return self
