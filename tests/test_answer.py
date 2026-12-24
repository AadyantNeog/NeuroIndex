import io
import json
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from neuroindex.answer.check import NO_CITATION, check_answer, check_answer_with_llm, overall
from neuroindex.answer.generate import Answer, GenerationError, Sentence, generate, parse
from neuroindex.search import Result
from neuroindex.verify.claims import CONTRADICTED, LABELS, NOT_ENOUGH, SUPPORTED


def reply(*sentences, answerable=True):
    return json.dumps({"answerable": answerable,
                       "sentences": [{"text": t, "sources": s} for t, s in sentences]})


def test_citations_are_cleaned_and_invented_ones_kept_apart():
    answer = parse(reply(("Polar codes work [1].", [1, 1, 9]), ("  ", [2])), paper_count=6)
    assert answer.sentences == (Sentence("Polar codes work.", (1,), (9,)),)


def test_refusals_give_no_sentences():
    assert parse(reply(("Something.", [1]), answerable=False), 6) == Answer(False, ())
    assert generate("q", []) == Answer(False, ())


@pytest.mark.parametrize("bad", ["not json", "{}", '{"answerable": true, "sentences": [{}]}'])
def test_a_broken_reply_is_an_error_not_an_empty_answer(bad):
    with pytest.raises(GenerationError):
        parse(bad, 6)


def test_overall_verdict():
    assert overall([NOT_ENOUGH, SUPPORTED, CONTRADICTED]) == SUPPORTED
    assert overall([NOT_ENOUGH, CONTRADICTED]) == CONTRADICTED
    assert overall([NOT_ENOUGH]) == NOT_ENOUGH
    assert overall([]) == NO_CITATION


class Checker:
    """Supports a sentence only when the cited title appears in it."""

    def check(self, claims, titles, abstracts):
        return np.array([[1.0, 0, 0] if t in c else [0, 0, 1.0] for c, t in zip(claims, titles)])


def test_each_sentence_is_checked_against_its_own_citations():
    papers = [Result(i, f"id{i}", f"T{i}", "abstract", "cs.IR", "", i, i, i) for i in (1, 2)]
    answer = Answer(True, (Sentence("about T2", (1, 2)), Sentence("about T2", (1,)),
                           Sentence("uncited", ())))
    checked = check_answer(answer, papers, Checker())
    assert [c.verdict for c in checked] == [SUPPORTED, NOT_ENOUGH, NO_CITATION]
    assert checked[0].by_source == {1: NOT_ENOUGH, 2: SUPPORTED}
    assert LABELS[0] == SUPPORTED


def test_one_server_crash_is_retried_and_two_are_reported(monkeypatch):
    papers = [Result(1, "id1", "T1", "abstract", "cs.IR", "", 1, 1, 1)]
    calls = []

    def crash(request, timeout):
        calls.append(1)
        if len(calls) == 2:
            return io.BytesIO(json.dumps(
                {"message": {"content": reply(("Fine.", [1]))}}).encode())
        raise urllib.error.HTTPError("u", 500, "crash", {}, io.BytesIO(b"terminated"))

    monkeypatch.setattr("urllib.request.urlopen", crash)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert generate("q", papers).sentences[0].text == "Fine."
    with pytest.raises(GenerationError, match="terminated"):
        generate("q", papers)


def test_an_empty_answer_is_retried_and_never_reported_as_a_refusal(monkeypatch):
    papers = [Result(1, "id1", "T1", "abstract", "cs.IR", "", 1, 1, 1)]
    replies, schemas = [reply(), reply(("Fine.", [1]))], []

    def fake(message, schema, url, model):
        schemas.append(schema["properties"]["sentences"].get("minItems"))
        return replies.pop(0)

    monkeypatch.setattr("neuroindex.answer.generate._ask", fake)
    assert generate("q", papers).sentences[0].text == "Fine."
    assert schemas == [None, 1]
    replies[:] = [reply(), reply()]
    with pytest.raises(GenerationError, match="empty"):
        generate("q", papers)


def test_small_counts_get_wide_intervals_not_false_certainty():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from answer_eval import share
    assert share(0, 5)["interval"] == [0.0, 0.522]
    assert share(0, 0)["value"] is None


def test_llm_check_gives_a_reason_only_for_flagged_sentences():
    papers = [Result(i, f"id{i}", f"T{i}", "abstract", "cs.IR", "", i, i, i) for i in (1, 2)]
    answer = Answer(True, (Sentence("fine", (1,)), Sentence("off", (1, 2)), Sentence("bare", ())))

    class Checker:
        def check(self, sources, sentences):
            assert sources[0].startswith("T1.")
            return [{"verdict": SUPPORTED if s == "fine" else NOT_ENOUGH, "differences": "a gap"}
                    for s in sentences]

    checked = check_answer_with_llm(answer, papers, Checker())
    assert [(c.verdict, c.reason) for c in checked] == [
        (SUPPORTED, ""), (NOT_ENOUGH, "a gap"), (NO_CITATION, "")]
