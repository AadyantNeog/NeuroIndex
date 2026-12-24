"""Compare the old and new claim checker on fresh answers.

  python scripts/verify_fresh.py generate   # answers to eval_sets/arxiv_questions_2.txt
  python scripts/verify_fresh.py edit       # careless and wrong rewrites of some sentences
  python scripts/verify_fresh.py sheet      # a shuffled sheet that does not say what is what
  python scripts/verify_fresh.py score      # needs eval_sets/fresh_labels.jsonl

No checker runs before the sheet has been judged, so its verdicts cannot influence the judge. The
rewrites use different instructions from the training data, so that the new checker is not rewarded
for recognising the style of its own training prompt.
"""

from __future__ import annotations

import json
import random
import sys
import urllib.request
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from answer_eval import questions, read, share
from scipy.stats import binomtest

from neuroindex.answer.check import overall
from neuroindex.answer.generate import MODEL, PAPERS, URL, GenerationError, generate
from neuroindex.evaluation.record import ROOT, save
from neuroindex.ingest.arxiv import clean_latex
from neuroindex.verify.claims import SUPPORTED

ANSWERS = ROOT / "data" / "answers" / "answers_fresh.jsonl"
EDITS = ROOT / "data" / "answers" / "edits_fresh.jsonl"
SHEET = ROOT / "eval_sets" / "fresh_sheet.jsonl"
KEY = ROOT / "eval_sets" / "fresh_key.json"  # which rows were edited; not opened while judging
LABELS = ROOT / "eval_sets" / "fresh_labels.jsonl"
NATURAL, EDITED = 100, 40
INSTRUCTIONS = {
    "overreach": "Someone summarised the source carelessly. Rewrite the summary sentence the way "
                 "they would have written it: nearly the same, but claiming a little more than the "
                 "source really says. Keep it natural and do not make it absurd.",
    "wrong": "Rewrite the summary sentence so that it gets one fact from the source wrong. Keep the "
             "rest the same, and make the mistake one that a tired reader could make.",
}


def make_answers() -> None:
    from neuroindex.search import SearchEngine

    engine, rows = SearchEngine.load(), []
    for question in questions("arxiv_questions_2"):
        papers, _ = engine.search(question, PAPERS)
        try:
            answer = generate(question, papers)
        except GenerationError as error:
            rows.append({"question": question, "error": str(error)})
            continue
        rows.append({"question": question, "answerable": answer.answerable,
                     "papers": [asdict(p) for p in papers],
                     "sentences": [asdict(s) for s in answer.sentences]})
    ANSWERS.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "questions,", sum(bool(r.get("answerable")) for r in rows), "answered,",
          sum(len(r.get("sentences", [])) for r in rows), "sentences")


def natural_sample() -> list[dict]:
    trained = {json.loads(line)["arxiv_id"] for line in
               (ROOT / "data" / "verify" / "synthetic.jsonl").read_text(encoding="utf-8").splitlines()}
    items = [{"question": r["question"], "sentence": s["text"],
              "arxiv_ids": [r["papers"][n - 1]["arxiv_id"] for n in s["sources"]]}
             for r in read(ANSWERS) for s in r.get("sentences", []) if s["sources"]]
    items = [i for i in items if not set(i["arxiv_ids"]) & trained]
    return random.Random(21).sample(items, min(NATURAL, len(items)))


def papers() -> dict[str, dict]:
    return {p["arxiv_id"]: p for r in read(ANSWERS) for p in r.get("papers", [])}


def make_edits() -> None:
    known, rng, out = papers(), random.Random(22), []
    single = [i for i in natural_sample() if len(i["arxiv_ids"]) == 1]
    rng.shuffle(single)
    for number, item in enumerate(single[:2 * EDITED]):
        kind = ("overreach", "wrong")[number % 2]
        source = known[item["arxiv_ids"][0]]
        body = {"model": MODEL, "stream": False, "think": False,
                "options": {"temperature": 0.5, "seed": 13, "num_ctx": 2048, "num_predict": 150},
                "messages": [{"role": "user", "content":
                              f"Source:\n{source['title']}. {clean_latex(source['abstract'])}\n\n"
                              f"Summary sentence: {item['sentence']}\n\n{INSTRUCTIONS[kind]} "
                              "Reply with the new sentence only."}]}
        request = urllib.request.Request(f"{URL}/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            text = json.load(response)["message"]["content"].strip().strip('"')
        if text.lower() != item["sentence"].lower():
            out.append({**item, "sentence": text, "kind": kind})
    EDITS.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    print(Counter(r["kind"] for r in out))


def make_sheet() -> None:
    if SHEET.exists():
        sys.exit(f"{SHEET.name} exists; redrawing would orphan its labels")
    rows = [{**i, "kind": "natural"} for i in natural_sample()] + read(EDITS)
    random.Random(23).shuffle(rows)
    KEY.write_text(json.dumps([r.pop("kind") for r in rows]) + "\n")
    SHEET.write_text("".join(json.dumps({"id": n, **r}) + "\n" for n, r in enumerate(rows)),
                     encoding="utf-8")
    print(len(rows), "sentences to judge")


def verdicts(model: Path, rows: list[dict]) -> list[str]:
    from neuroindex.verify.checker import ClaimChecker, decide

    known, asked = papers(), [(i, a) for i, r in enumerate(rows) for a in r["arxiv_ids"]]
    labels = decide(ClaimChecker(model).check(
        [rows[i]["sentence"] for i, _ in asked], [known[a]["title"] for _, a in asked],
        [(clean_latex(known[a]["abstract"]),) for _, a in asked]))
    grouped: dict[int, list[str]] = {}
    for (i, _), label in zip(asked, labels):
        grouped.setdefault(i, []).append(label)
    return [overall(grouped[i]) for i in range(len(rows))]


def score() -> None:
    rows, kinds, truth = read(SHEET), json.loads(KEY.read_text()), {}
    for row in read(LABELS):  # a human label always beats a model's
        if row["id"] not in truth or row["labeller"] == "human":
            truth[row["id"]] = row
    if len(truth) < len(rows):
        sys.exit(f"{len(rows) - len(truth)} sentences have no label yet")
    good = np.array([truth[i]["label"] == SUPPORTED for i in range(len(rows))])
    kind, models = np.array(kinds), ROOT / "data" / "models"
    flagged = {name: np.array([v != SUPPORTED for v in verdicts(models / folder, rows)])
               for name, folder in (("old", "verify-plain"), ("new", "verify-cs"))}
    groups = {"false_alarms_on_good_sentences": good,
              "caught_natural_overreach": ~good & (kind == "natural"),
              "caught_careless_rewrites": ~good & (kind == "overreach"),
              "caught_wrong_rewrites": ~good & (kind == "wrong")}
    results = {name: {g: share(int(f[m].sum()), int(m.sum())) for g, m in groups.items()}
               for name, f in flagged.items()}
    bad = ~good
    only_new, only_old = (int((bad & flagged[a] & ~flagged[b]).sum())
                          for a, b in (("new", "old"), ("old", "new")))
    natural = kind == "natural"
    results["comparison"] = {
        "bad_caught_only_by_new": only_new, "bad_caught_only_by_old": only_old,
        # McNemar's exact test: could this split of disagreements be chance?
        "p_value": float(binomtest(only_new, only_new + only_old).pvalue)
        if only_new + only_old else 1.0,
        "natural_flags_that_were_right": {
            name: share(int((f & natural & bad).sum()), int((f & natural).sum()))
            for name, f in flagged.items()},
        "judged": {k: f"{int((good & (kind == k)).sum())} good of {int((kind == k).sum())}"
                   for k in ("natural", "overreach", "wrong")},
        "labels_by": dict(Counter(r["labeller"] for r in truth.values()))}
    save("verify_fresh", {"natural": NATURAL, "edited_per_kind": EDITED}, results)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    {"generate": make_answers, "edit": make_edits, "sheet": make_sheet,
     "score": score}[sys.argv[1]]()
