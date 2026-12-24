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

ROOT = Path(__file__).resolve().parents[3]
NO_CITATION = "no_citation"


@dataclass(frozen=True)
class CheckedSentence:
    sentence: Sentence
    verdict: str
    by_source: dict[int, str]  # what each cited paper alone says about the sentence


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
