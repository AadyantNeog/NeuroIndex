import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from neuroindex.retrieval.fusion import rrf
from neuroindex.search import SearchEngine


class Reranker:
    """Prefers papers whose text contains the most x's."""

    def score(self, queries, texts):
        assert len(queries) == len(texts)
        return np.array([t.count("x") for t in texts], dtype=np.float32)


@pytest.fixture
def make(tmp_path):
    path = tmp_path / "papers.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE papers (pos INTEGER PRIMARY KEY, arxiv_id TEXT, title TEXT, "
                "abstract TEXT, search_text TEXT, categories TEXT, updated TEXT)")
    con.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?)",
                    [(i, f"id{i}", f"title {i}", f"abstract {i}", "x" * i, "cs.IR", "2026-01-01")
                     for i in range(6)])
    con.commit()
    con.close()

    def build(bm25, dense, reranker=None, **options):
        engine = SimpleNamespace(
            config={"depth": 4},
            bm25=SimpleNamespace(search=lambda q, k: (np.array([bm25]), None)),
            dense=SimpleNamespace(encoder=SimpleNamespace(queries=lambda q: None),
                                  search_vectors=lambda v, k: (np.array([dense]), None)),
            merge=lambda a, b, k: rrf([a, b], k))
        return SearchEngine(engine, reranker, db=path, **options)
    return build


def test_without_reranker_keeps_the_merged_order(make):
    results, times = make([1, 2, -1, -1], [1, 3, 2, -1]).search("q", 3)
    assert [r.arxiv_id for r in results] == ["id1", "id2", "id3"]
    assert (results[2].bm25_rank, results[2].dense_rank) == (None, 2)
    assert times["total"] >= times["rerank"] >= 0


def test_reranker_reorders_only_its_depth(make):
    engine = make([1, 2, 3, 4], [1, 2, 3, 4], Reranker(), depth=3, weight=None)
    results, _ = engine.search("q", 4)
    assert [r.arxiv_id for r in results] == ["id3", "id2", "id1", "id4"]
    assert [r.search_rank for r in results] == [3, 2, 1, 4]
    assert results[0].title == "title 3" and results[0].url.endswith("/id3")


def test_no_matches_and_empty_query(make):
    engine = make([-1, -1, -1, -1], [-1, -1, -1, -1], Reranker())
    assert engine.search("q")[0] == []
    with pytest.raises(ValueError):
        engine.search("   ")


def test_missing_data_gives_a_clear_message(monkeypatch, tmp_path):
    monkeypatch.setattr("neuroindex.search.DB", tmp_path / "nothing.sqlite")
    with pytest.raises(FileNotFoundError, match="README"):
        SearchEngine.load()
    assert not (tmp_path / "nothing.sqlite").exists()
