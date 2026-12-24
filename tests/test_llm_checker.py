import io
import json

from neuroindex.verify.claims import NOT_ENOUGH, SUPPORTED
from neuroindex.verify.llm_checker import DoubleChecker, LLMChecker


def answer_with(monkeypatch, content):
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: io.BytesIO(
        json.dumps({"message": {"content": content}}).encode()))


def test_a_clear_verdict_is_used(monkeypatch):
    answer_with(monkeypatch, json.dumps({"verdict": SUPPORTED}))
    assert LLMChecker("direct").check(["source"], ["sentence"]) == [{"verdict": SUPPORTED}]


def test_a_cut_off_or_odd_reply_never_counts_as_supported(monkeypatch):
    for content in ('{"closest_text": "abc', '{"verdict": "fine"}', "[]"):
        answer_with(monkeypatch, content)
        assert LLMChecker().check(["source"], ["sentence"])[0]["verdict"] == NOT_ENOUGH


def test_a_flag_needs_both_checks_and_good_sentences_are_asked_once(monkeypatch):
    checker, asked = DoubleChecker(), []

    def fake(verdicts):
        def check(sources, sentences):
            asked.append(list(sentences))
            return [{"verdict": verdicts[s]} for s in sentences]
        return check

    monkeypatch.setattr(checker.first, "check",
                        fake({"good": SUPPORTED, "misread": NOT_ENOUGH, "bad": NOT_ENOUGH}))
    monkeypatch.setattr(checker.second, "check", fake({"misread": SUPPORTED, "bad": NOT_ENOUGH}))
    replies = checker.check(["s"] * 3, ["good", "misread", "bad"])
    assert [r["verdict"] for r in replies] == [SUPPORTED, SUPPORTED, NOT_ENOUGH]
    assert asked[1] == ["misread", "bad"]
