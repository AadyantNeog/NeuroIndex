import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from neuroindex.answer.generate import Answer, GenerationError, Sentence
from neuroindex.search import Result
from neuroindex.verify.claims import NOT_ENOUGH, SUPPORTED
from neuroindex.web.app import UNCHECKED, create_app

PAPERS = [Result(i, f"id{i}", f"Title {i}", r"An \emph{abstract}.", "cs.IR", "2026-01-01", i, i, None)
          for i in range(1, 11)]


class Engine:
    engine = SimpleNamespace(size=10_000)

    def search(self, question, k):
        return PAPERS[:k], {"total": 12.0}


class Checker:
    def check(self, sources, sentences):
        if sentences == ["breaks"]:
            raise OSError("server gone")
        bad = sentences == ["off"]
        return [{"verdict": NOT_ENOUGH if bad else SUPPORTED, "differences": "a gap"}
                for _ in sentences]


def ask(write=None, **body):
    app = create_app(Engine(), write or (lambda q, p: Answer(False, ())), Checker())
    reply = TestClient(app).post("/api/ask", json=body)
    assert reply.status_code == 200
    return [json.loads(line) for line in reply.text.splitlines()]


def test_a_full_answer_streams_in_order():
    seen = []

    def write(question, papers):
        seen.append(len(papers))
        return Answer(True, tuple(Sentence(t, (1,)) for t in ("fine", "off", "breaks")))

    events = ask(write, question=" how? ")
    assert [e["type"] for e in events] == ["papers", "answer", "check", "check", "check", "done"]
    assert len(events[0]["papers"]) == 10 and seen == [6]
    assert events[0]["papers"][0]["abstract"] == "An abstract."
    verdicts = {e["index"]: (e["verdict"], e["reason"]) for e in events if e["type"] == "check"}
    assert verdicts == {0: (SUPPORTED, ""), 1: (NOT_ENOUGH, "a gap"), 2: (UNCHECKED, "")}


def test_search_only_never_calls_the_language_model():
    def write(question, papers):
        raise AssertionError

    assert [e["type"] for e in ask(write, question="q", answer=False)] == ["papers", "done"]


def test_papers_still_arrive_when_the_language_model_is_down():
    def write(question, papers):
        raise GenerationError("Cannot reach Ollama")

    events = ask(write, question="q")
    assert [e["type"] for e in events] == ["papers", "error"]


@pytest.mark.parametrize("question, status", [("", 422), ("x" * 301, 422)])
def test_bad_questions_are_rejected(question, status):
    client = TestClient(create_app(Engine(), None, None))
    assert client.post("/api/ask", json={"question": question}).status_code == status
    assert ask(question="   ")[0]["type"] == "error"


def test_the_page_shows_the_real_corpus_size():
    page = TestClient(create_app(Engine(), None, None)).get("/").text
    assert "10,000 papers" in page and "{{" not in page
