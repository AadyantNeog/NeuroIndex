"""Ask a question. Get an answer with citations, and a check of every sentence.

  python scripts/ask.py                          # type questions one after another
  python scripts/ask.py "how do polar codes work"
"""

from __future__ import annotations

import argparse
import itertools
import sys
import textwrap
import time

from neuroindex.answer.check import (
    NO_CITATION,
    CheckedSentence,
    check_answer,
    check_answer_with_llm,
    load_checker,
)
from neuroindex.answer.generate import PAPERS, GenerationError, generate
from neuroindex.search import Result, SearchEngine
from neuroindex.verify.claims import CONTRADICTED, NOT_ENOUGH, SUPPORTED
from neuroindex.verify.llm_checker import DoubleChecker

MARKS = {SUPPORTED: "[ok]      ", CONTRADICTED: "[CONFLICT]", NOT_ENOUGH: "[UNPROVEN]",
         NO_CITATION: "[NO SOURCE]"}


def show(checked: list[CheckedSentence], papers: list[Result]) -> None:
    if not checked:
        print("\nThe papers found do not answer this question. Closest matches:")
    for item in checked:
        cites = "".join(f"[{n}]" for n in item.sentence.sources)
        print("\n" + textwrap.fill(f"{MARKS[item.verdict]} {item.sentence.text} {cites}", 96,
                                   subsequent_indent=" " * 11))
        if item.reason:
            print(textwrap.fill(f"why: {textwrap.shorten(item.reason, 320)}", 96,
                                initial_indent=" " * 11, subsequent_indent=" " * 11))
        if item.sentence.invalid_sources:
            print(f"           cites papers that do not exist: {item.sentence.invalid_sources}")
    flagged = sum(item.verdict != SUPPORTED for item in checked)
    if checked:
        print(f"\n{flagged} of {len(checked)} sentences flagged. Checks are automatic and can be "
              "wrong:\nan [ok] sentence can still misstate its source.\n\nSources")
    for number, paper in enumerate(papers, 1):
        print(f"  [{number}] {textwrap.shorten(paper.title, 84)}\n      {paper.url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*")
    parser.add_argument("--size", type=int, default=500_000, choices=(10_000, 100_000, 500_000))
    parser.add_argument("--checker", choices=("qwen", "trained"), default="qwen",
                        help="qwen finds more mistakes; trained is faster and flags less")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from transformers.utils import logging
    logging.disable_progress_bar()
    print(f"Loading {args.size:,} papers...", file=sys.stderr)
    engine = SearchEngine.load(args.size, live=True)
    if args.checker == "qwen":
        checker, run_check = DoubleChecker(), check_answer_with_llm
    else:
        checker, run_check = load_checker(), check_answer
    engine.search("warm up", 1)

    def answer(question: str) -> None:
        marks = [time.perf_counter()]
        papers, _ = engine.search(question, PAPERS)
        marks.append(time.perf_counter())
        try:
            made = generate(question, papers)
        except GenerationError as error:
            print(error)
            return
        marks.append(time.perf_counter())
        try:
            checked = run_check(made, papers, checker)
        except OSError as error:
            print(f"The answer was written but could not be checked, so it is not shown: {error}")
            return
        marks.append(time.perf_counter())
        show(checked, papers)
        search, write, check = (b - a for a, b in itertools.pairwise(marks))
        print(f"\nsearch {search:.2f} s, writing {write:.1f} s, checking {check:.2f} s")

    if args.question:
        answer(" ".join(args.question))
        return
    print("Type a question, or press Enter on an empty line to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        answer(question)


if __name__ == "__main__":
    main()
