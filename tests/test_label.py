import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import label


def test_pool_is_deduplicated_repeatable_and_drops_padding():
    rankings = {"bm25": [[5, 3, -1]], "dense": [[3, 9, 7]], "hybrid": [[3, 5, 9]]}
    first = label.pool(rankings, 0, "q")
    assert sorted(first) == [3, 5, 7, 9]
    assert first == label.pool(rankings, 0, "q")


def row(grade, labeller):
    return json.dumps({"question_id": "q", "arxiv_id": "a", "grade": grade,
                       "labeller": labeller}) + "\n"


def test_later_label_corrects_an_earlier_one(tmp_path, monkeypatch):
    monkeypatch.setattr(label, "LABELS", tmp_path / "labels.jsonl")
    label.LABELS.write_text(row(0, "human") + row(2, "human"))
    assert label.read_labels() == {"q": {"a": 2}}


def test_a_model_never_overrides_a_human(tmp_path, monkeypatch):
    monkeypatch.setattr(label, "LABELS", tmp_path / "labels.jsonl")
    label.LABELS.write_text(row(1, "model") + row(2, "human") + row(0, "model"))
    assert label.read_labels() == {"q": {"a": 2}}


@pytest.fixture
def batch(tmp_path, monkeypatch):
    question = "how do x"
    monkeypatch.setattr(label, "LABELS", tmp_path / "labels.jsonl")
    monkeypatch.setattr(label, "QUESTIONS", tmp_path / "questions.txt")
    label.QUESTIONS.write_text(question + "\n")
    qid = next(iter(label.read_questions()))
    (tmp_path / "batch_1.txt").write_text(f"[{qid} 1.1] T\nabstract\n\n[{qid} 2.2] U\nabstract\n")
    return tmp_path, qid


def test_import_records_the_labeller(batch):
    folder, qid = batch
    (folder / "grades_1.txt").write_text(f"{qid} 1.1 2\n{qid} 2.2 0\n")
    label.import_grades(folder, "model")
    assert label.read_labels() == {qid: {"1.1": 2, "2.2": 0}}
    assert {r["labeller"] for r in label.read_label_rows().values()} == {"model"}


@pytest.mark.parametrize("bad", ["{q} 1.1 2\n", "{q} 1.1 2\n{q} 2.2 7\n",
                                 "{q} 1.1 2\n{q} 2.2 0\n{q} 9.9 1\n"])
def test_import_rejects_missing_invalid_or_invented_grades(batch, bad):
    folder, qid = batch
    (folder / "grades_1.txt").write_text(bad.replace("{q}", qid))
    with pytest.raises(SystemExit):
        label.import_grades(folder, "model")
    assert not label.LABELS.exists()
