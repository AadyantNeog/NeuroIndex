"""Can the language model that writes the answers also check them?

  python scripts/verify_llm.py dev     # compare prompts on papers held out of checker training
  python scripts/verify_llm.py confirm # asking twice, on held-out sentences dev did not use
  python scripts/verify_llm.py double  # asking twice, on the judged sentences
  python scripts/verify_llm.py test    # the chosen prompt on both judged sets of answer sentences
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter

import numpy as np
import verify_fresh as fresh
from answer_eval import LABELLED, abstracts, read, share
from answer_eval import SHEET as FIRST_SHEET

from neuroindex.answer.check import overall
from neuroindex.evaluation.record import ROOT, save
from neuroindex.ingest.arxiv import clean_latex
from neuroindex.verify.claims import SUPPORTED
from neuroindex.verify.llm_checker import PROMPTS, DoubleChecker, LLMChecker
from neuroindex.verify.train import synthetic_examples, synthetic_rows

DEV_PER_KIND = 80


def dev() -> None:
    rows = synthetic_examples(synthetic_rows("dev"), seed=13)
    random.Random(13).shuffle(rows)
    chosen, count = [], Counter()
    for row in rows:
        kind = row[3].split("_")[0]
        if kind in ("faithful", "extended", "swapped") and count[kind] < DEV_PER_KIND:
            count[kind] += 1
            chosen.append((*row[:3], kind))
    kinds = np.array([c[3] for c in chosen])
    path = ROOT / "results" / "verify_llm_dev.json"
    results = json.loads(path.read_text())["results"] if path.exists() else {}
    for style in (s for s in PROMPTS if s not in results):
        began = time.perf_counter()
        replies = LLMChecker(style).check([c[0] for c in chosen], [c[1] for c in chosen])
        flagged = np.array([r["verdict"] != SUPPORTED for r in replies])
        results[style] = {
            "flagged": {k: share(int(flagged[kinds == k].sum()), int((kinds == k).sum()))
                        for k in ("faithful", "extended", "swapped")},
            "malformed_replies": sum("failed" in r for r in replies),
            "seconds_per_sentence": round((time.perf_counter() - began) / len(chosen), 2)}
        # Balanced accuracy: the average of catching mistakes and leaving good sentences alone.
        caught = flagged[kinds != "faithful"].mean()
        results[style]["balanced_accuracy"] = round(
            float((caught + 1 - flagged[kinds == "faithful"].mean()) / 2), 3)
        print(style, json.dumps(results[style]), flush=True)
    best = max(results, key=lambda s: results[s]["balanced_accuracy"])
    save("verify_llm_dev", {"chosen": best}, results)
    print("chosen:", best)


def confirm() -> None:
    """Does asking twice cut false alarms on sentences that no prompt was compared on?"""
    rows = synthetic_examples(synthetic_rows("dev"), seed=13)
    random.Random(13).shuffle(rows)  # the same order as dev(), so its rows can be skipped
    count, fresh_rows = Counter(), []
    for row in rows:
        kind = row[3].split("_")[0]
        if kind in ("faithful", "extended", "swapped"):
            count[kind] += 1
            if DEV_PER_KIND < count[kind] <= DEV_PER_KIND + 150:
                fresh_rows.append((*row[:3], kind))
    kinds = np.array([r[3] for r in fresh_rows])
    replies = DoubleChecker().check([r[0] for r in fresh_rows], [r[1] for r in fresh_rows])
    once = np.array([r.get("first_verdict", r["verdict"]) != SUPPORTED for r in replies])
    twice = np.array([r["verdict"] != SUPPORTED for r in replies])
    results = {name: {k: share(int(f[kinds == k].sum()), int((kinds == k).sum()))
                      for k in ("faithful", "extended", "swapped")}
               for name, f in (("asked_once", once), ("asked_twice", twice))}
    save("verify_llm_confirm", {}, results)
    print(json.dumps(results, indent=1))


def test() -> None:
    style = json.loads((ROOT / "results" / "verify_llm_dev.json").read_text())["config"]["chosen"]
    if len(sys.argv) > 2:
        style = sys.argv[2]
    checker, results, details = LLMChecker(style), {}, []
    first = {r["id"]: r["label"] == SUPPORTED for r in read(LABELLED)}
    second = {r["id"]: r["label"] == SUPPORTED for r in read(fresh.LABELS)}
    sets = {"first": (read(FIRST_SHEET), first, ["natural"] * len(first), abstracts()),
            "fresh": (read(fresh.SHEET), second, json.loads(fresh.KEY.read_text()), fresh.papers())}
    groups: dict[str, list[tuple[bool, bool]]] = {}
    for name, (rows, truth, kinds, papers) in sets.items():
        asked = [(i, a) for i, r in enumerate(rows) for a in r["arxiv_ids"]]
        replies = checker.check(
            [f"{papers[a]['title']}. {clean_latex(papers[a]['abstract'])}" for _, a in asked],
            [rows[i]["sentence"] for i, _ in asked])
        by_row: dict[int, list[str]] = {}
        for (i, _), reply in zip(asked, replies):
            by_row.setdefault(i, []).append(reply["verdict"])
        for i, row in enumerate(rows):
            flagged, good = overall(by_row[i]) != SUPPORTED, truth[row["id"]]
            kind = "natural" if kinds[i] == "natural" else "rewritten"
            groups.setdefault(f"{kind}_{'good' if good else 'bad'}", []).append((flagged, good))
            details.append({"set": name, "id": row["id"], "kind": kinds[i], "good": good,
                            "flagged": flagged, "sentence": row["sentence"],
                            "replies": [r for (j, _), r in zip(asked, replies) if j == i]})
    for group, values in sorted(groups.items()):
        results[f"flagged_{group}"] = share(sum(f for f, _ in values), len(values))
    save(f"verify_llm_test_{style}", {"style": style}, results)
    (ROOT / "data" / "answers" / f"llm_checker_{style}.jsonl").write_text(
        "".join(json.dumps(d) + "\n" for d in details), encoding="utf-8")
    print(json.dumps(results, indent=1))


def double() -> None:
    """Asking twice on the judged sentences, from the two saved runs of test()."""
    runs = [read(ROOT / "data" / "answers" / f"llm_checker_{s}.jsonl")
            for s in ("stepwise", "stepwise_omissions")]
    groups: dict[str, list[bool]] = {}
    for first, second in zip(*runs):
        assert (first["set"], first["id"]) == (second["set"], second["id"])
        kind = "natural" if first["kind"] == "natural" else "rewritten"
        groups.setdefault(f"flagged_{kind}_{'good' if first['good'] else 'bad'}", []).append(
            first["flagged"] and second["flagged"])
    results = {g: share(sum(v), len(v)) for g, v in sorted(groups.items())}
    save("verify_llm_test_double", {}, results)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    {"dev": dev, "test": test, "confirm": confirm, "double": double}[sys.argv[1]]()
