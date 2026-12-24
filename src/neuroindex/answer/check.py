"""Check each generated sentence against the papers it cites."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from neuroindex.answer.generate import Answer, Sentence
from neuroindex.ingest.arxiv import clean_latex
from neuroindex.search import Result
from neuroindex.verify.checker import ClaimChecker, decide
from neuroindex.verify.claims import CONTRADICTED, NOT_ENOUGH, SUPPORTED
from neuroindex.verify.llm_checker import DoubleChecker

ROOT = Path(__file__).resolve().parents[3]
NO_CITATION = "no_citation"


@dataclass(frozen=True)
class CheckedSentence:
    sentence: Sentence
    verdict: str
    by_source: dict[int, str]  # what each cited paper alone says about the sentence
    reason: str = ""  # why it was flagged, if the checker can say


def overall(labels: list[str]) -> str:
    """One supporting paper is enough. A contradiction only counts if nothing supports it."""
    if not labels:
        return NO_CITATION
    for label in (SUPPORTED, CONTRADICTED):
        if label in labels:
            return label
    return NOT_ENOUGH


def load_checker() -> ClaimChecker:
    config = yaml.safe_load((ROOT / "configs" / "stage4.yaml").read_text())
    path = ROOT / "data" / "models" / config["model"]
    if not path.exists():
        raise FileNotFoundError(f"No trained claim checker at {path}. See the README to train it.")
    return ClaimChecker(path)


def check_answer(answer: Answer, papers: list[Result],
                 checker: ClaimChecker) -> list[CheckedSentence]:
    asked = [(i, n) for i, s in enumerate(answer.sentences) for n in s.sources]
    labels = {}
    if asked:
        cited = [papers[n - 1] for _, n in asked]
        labels = dict(zip(asked, decide(checker.check(
            [answer.sentences[i].text for i, _ in asked], [p.title for p in cited],
            [(clean_latex(p.abstract),) for p in cited]))))
    out = []
    for i, sentence in enumerate(answer.sentences):
        by_source = {n: labels[i, n] for n in sentence.sources}
        out.append(CheckedSentence(sentence, overall(list(by_source.values())), by_source))
    return out


def check_answer_with_llm(answer: Answer, papers: list[Result],
                          checker: DoubleChecker) -> list[CheckedSentence]:
    """Like check_answer, but the language model checks and says what it objects to."""
    asked = [(i, n) for i, s in enumerate(answer.sentences) for n in s.sources]
    replies = dict(zip(asked, checker.check(
        [f"{papers[n - 1].title}. {clean_latex(papers[n - 1].abstract)}" for _, n in asked],
        [answer.sentences[i].text for i, _ in asked])))
    out = []
    for i, sentence in enumerate(answer.sentences):
        by_source = {n: replies[i, n]["verdict"] for n in sentence.sources}
        verdict = overall(list(by_source.values()))
        reasons = [str(replies[i, n].get("differences", "")).strip() for n in sentence.sources
                   if by_source[n] == verdict]
        out.append(CheckedSentence(sentence, verdict, by_source,
                                   "" if verdict == SUPPORTED or not reasons else reasons[0]))
    return out
