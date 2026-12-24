import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from neuroindex.live.index import LiveIndex, keep_visible
from neuroindex.live.store import Paper, UpdateStore
from neuroindex.retrieval.bm25 import BM25Retriever
from neuroindex.retrieval.dense import DenseRetriever
from neuroindex.retrieval.fusion import rrf
from neuroindex.search import SearchEngine

TOPICS = ("robot grasping with tactile sensors", "polar codes for channel coding",
          "graph neural networks and smoothing", "speech recognition in noise")
TEXTS = [f"{TOPICS[i % 4]} study number{i} {'extra words ' * (i % 5)}" for i in range(40)]


class Encoder:
    """A vector that depends only on which words appear, so equal texts get equal vectors."""

    def documents(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, sum(map(ord, word)) % 64] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    queries = documents


def paper(arxiv_id, text):
    return Paper(arxiv_id, text.split()[0], text, text, "cs.IR", "2026-12-24")


@pytest.fixture
def make(tmp_path):
    base = tmp_path / "base.sqlite"
    con = sqlite3.connect(base)
    con.execute("CREATE TABLE papers (pos INTEGER PRIMARY KEY, arxiv_id TEXT UNIQUE, title TEXT, "
                "abstract TEXT, search_text TEXT, categories TEXT, updated TEXT)")
    con.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?)",
                    [(i, f"id{i}", "t", t, t, "cs.IR", "2026") for i, t in enumerate(TEXTS)])
    con.commit()
    con.close()

    def build():
        encoder, bm25 = Encoder(), BM25Retriever(2.0, 0.6).build(TEXTS)
        engine = SimpleNamespace(size=len(TEXTS), bm25=bm25, config={"depth": 10},
                                 dense=DenseRetriever(encoder, encoder.documents(TEXTS)),
                                 merge=lambda a, b, k: rrf([a, b], k))
        lengths = [len(ids) for ids in bm25._tokens[0]]
        store = UpdateStore(tmp_path / "live" / "updates.sqlite", base, len(TEXTS))
        return LiveIndex(engine, store, sum(lengths) / len(lengths))
    return build


def found(live, query, k=10):
    return [r.arxiv_id for r in SearchEngine(live, None).search(query, k)[0]]


def test_a_copy_of_a_main_paper_scores_exactly_the_same(make):
    live = make()
    live.upsert([paper("copy", TEXTS[7])])
    ids, scores = live.bm25.search(["speech recognition number7 noise"], 10)
    by_id = dict(zip(ids[0].tolist(), scores[0].tolist()))
    assert by_id[7] == pytest.approx(by_id[len(TEXTS)], rel=1e-5)
    ids, scores = live.dense.search_vectors(Encoder().queries([TEXTS[7]]), 2)
    assert set(ids[0].tolist()) == {7, len(TEXTS)}
    assert scores[0][0] == pytest.approx(scores[0][1], rel=1e-5)


def test_add_edit_and_delete_are_searchable_at_once(make):
    live = make()
    assert live.upsert([paper("new", "quantum teleportation protocol")]) == {
        "added": 1, "replaced": 0}
    assert found(live, "quantum teleportation")[0] == "new"

    live.upsert([paper("id1", "zebra migration patterns")])  # edit a paper in the main index
    assert found(live, "zebra migration")[0] == "id1"
    assert found(live, TEXTS[1]).count("id1") <= 1
    live.upsert([paper("id1", "volcano eruption records")])  # and again, now in the side index
    results, _ = SearchEngine(live, None).search("volcano eruption", 10)
    assert results[0].arxiv_id == "id1" and "volcano" in results[0].abstract

    assert live.delete(["id1", "new", "unknown"]) == 2
    everything = found(live, "volcano quantum zebra polar codes channel", 40)
    assert not {"id1", "new"} & set(everything)
    assert live.store.counts() == {"in_side_index": 0, "hidden_in_main_index": 1,
                                   "searchable": 39}


def test_updates_survive_a_restart(make):
    live = make()
    live.upsert([paper("new", "quantum teleportation protocol"), paper("id2", "edited text here")])
    live.delete(["id3"])
    before = found(live, "quantum edited text speech graph", 30)
    again = make()
    assert found(again, "quantum edited text speech graph", 30) == before
    assert "id3" not in before


def test_a_deleted_paper_can_come_back(make):
    live = make()
    live.delete(["id5"])
    live.upsert([paper("id5", TEXTS[5])])
    assert "id5" in found(live, TEXTS[5])
    assert live.delete(["id5"]) == 1 and live.delete(["id5"]) == 0


def test_a_failed_update_changes_nothing(make):
    live = make()
    with pytest.raises(ValueError):
        live.upsert([paper("same", "quantum one"), paper("same", "quantum two")])
    assert "same" not in found(live, "quantum")
    assert live.store.counts()["in_side_index"] == 0


def test_enough_results_even_when_the_top_ones_are_hidden():
    calls = []

    def search(want):
        calls.append(want)
        return np.arange(want), np.arange(want)[::-1].astype(float)

    ids, _ = keep_visible(search, frozenset(range(50)), k=10, limit=1000)
    assert ids.tolist() == list(range(50, 60))
    assert len(calls) > 1


def test_updates_for_another_index_size_are_refused(make, tmp_path):
    make()
    with pytest.raises(ValueError, match="40-paper"):
        UpdateStore(tmp_path / "live" / "updates.sqlite", tmp_path / "base.sqlite", 30)


def test_a_running_index_notices_changes_made_by_another_program(make):
    running, other = make(), make()
    other.upsert([paper("new", "quantum teleportation protocol")])
    other.delete(["id4"])
    results = found(running, "quantum teleportation graph neural", 30)
    assert "new" in results and "id4" not in results
    before = running.snapshot
    found(running, "quantum")
    assert running.snapshot is before  # nothing new, so nothing is reloaded


def test_bad_input_names_the_line():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from update import read_paper
    good = read_paper('{"id": "1", "title": "A \\\\emph{b}", "abstract": "c\\n d"}', 1)
    assert (good.title, good.search_text, good.categories) == ("A b", "A b c d", "unknown")
    for bad in ("nope", '{"id": "1"}', '{"id": "", "title": "t", "abstract": "a"}'):
        with pytest.raises(SystemExit, match="Line 7"):
            read_paper(bad, 7)
