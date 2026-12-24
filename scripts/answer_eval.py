"""Measure cited answers, and the claim checker on sentences a language model wrote.

  python scripts/answer_eval.py generate   # answers for the arXiv and unanswerable questions
  python scripts/answer_eval.py corrupt    # deliberately false versions of supported sentences
  python scripts/answer_eval.py sample     # draw a blind labelling sheet, without verdicts
  python scripts/answer_eval.py label      # judge the sheet yourself (stop any time with q)
  python scripts/answer_eval.py score

The sheet holds every flagged sentence (up to a limit) and a random share of the unflagged ones, so
the two groups are always reported separately.
"""

from __future__ import annotations

import json
import random
import sys
import textwrap
import time
import urllib.request
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from neuroindex.answer.check import NO_CITATION, check_answer, load_checker
from neuroindex.answer.generate import MODEL, PAPERS, URL, GenerationError, generate
from neuroindex.evaluation.record import save
from neuroindex.ingest.arxiv import clean_latex
from neuroindex.verify.checker import decide
from neuroindex.verify.claims import LABELS, SUPPORTED

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "answers"
ANSWERS, FALSE = FOLDER / "answers.jsonl", ROOT / "eval_sets" / "false_sentences.jsonl"
SHEET = ROOT / "eval_sets" / "answer_sheet.jsonl"  # sentences and arXiv ids, no abstracts
VERDICTS = ROOT / "eval_sets" / "answer_verdicts.json"  # kept apart so that labelling stays blind
LABELLED = ROOT / "eval_sets" / "answer_labels.jsonl"
MAX_FLAGGED, UNFLAGGED, CORRUPTED = 60, 75, 60


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def questions(name: str) -> list[str]:
    lines = (ROOT / "eval_sets" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def generate_all() -> None:
    from neuroindex.search import SearchEngine

    engine, checker = SearchEngine.load(), load_checker()
    FOLDER.mkdir(parents=True, exist_ok=True)
    rows, writing = [], []
    for kind in ("arxiv_questions", "unanswerable_questions"):
        for question in questions(kind):
            papers, _ = engine.search(question, PAPERS)
            began = time.perf_counter()
            try:
                answer = generate(question, papers)
            except GenerationError as error:
                rows.append({"kind": kind, "question": question, "error": str(error)})
                continue
            writing.append(time.perf_counter() - began)
            rows.append({
                "kind": kind, "question": question, "answerable": answer.answerable,
                "papers": [asdict(p) for p in papers],
                "sentences": [{"text": c.sentence.text, "sources": c.sentence.sources,
                               "invalid_sources": c.sentence.invalid_sources, "verdict": c.verdict}
                              for c in check_answer(answer, papers, checker)]})
        print(f"{kind} done", flush=True)
    ANSWERS.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    good = [r for r in rows if "error" not in r]
    arxiv = [r for r in good if r["kind"] == "arxiv_questions"]
    off_topic = [r for r in good if r["kind"] != "arxiv_questions"]
    sentences = [s for r in arxiv for s in r["sentences"]]
    result = {
        "failed": len(rows) - len(good),
        "arxiv_answered": f"{sum(r['answerable'] for r in arxiv)}/{len(arxiv)}",
        "off_topic_refused": f"{sum(not r['answerable'] for r in off_topic)}/{len(off_topic)}",
        "sentences": len(sentences),
        "verdicts": dict(Counter(s["verdict"] for s in sentences)),
        "sentences_with_invented_citations": sum(bool(s["invalid_sources"]) for s in sentences),
        "sentences_citing_several_papers": sum(len(s["sources"]) > 1 for s in sentences),
        "writing_seconds": {k: round(float(np.percentile(writing, q)), 1)
                            for k, q in (("p50", 50), ("p95", 95))},
    }
    save("answers", {"model": MODEL, "papers": PAPERS}, result)
    print(json.dumps(result, indent=1))


def cited(row: dict, sentence: dict) -> list[dict]:
    return [row["papers"][n - 1] for n in sentence["sources"]]


def corrupt() -> None:
    """Have the language model change one fact in sentences the checker accepted."""
    rng, checker = random.Random(13), load_checker()
    pool = [(r, s) for r in read(ANSWERS) if r["kind"] == "arxiv_questions" and "error" not in r
            for s in r["sentences"] if s["verdict"] == SUPPORTED and len(s["sources"]) == 1]
    out = []
    for row, sentence in rng.sample(pool, min(CORRUPTED, len(pool))):
        body = {"model": MODEL, "stream": False, "think": False,
                "options": {"temperature": 0.3, "seed": 13, "num_predict": 150},
                "messages": [{"role": "user", "content":
                              "Rewrite this sentence so that it becomes clearly false, by changing "
                              "one key fact (reverse the finding, or swap a method, number or "
                              "direction). Keep the wording and length otherwise the same. Reply "
                              f"with the sentence only.\n\n{sentence['text']}"}]}
        request = urllib.request.Request(f"{URL}/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            text = json.load(response)["message"]["content"].strip().strip('"')
        paper = cited(row, sentence)[0]
        verdict = decide(checker.check([text], [paper["title"]],
                                       [(clean_latex(paper["abstract"]),)]))[0]
        out.append({"original": sentence["text"], "false": text, "arxiv_id": paper["arxiv_id"],
                    "verdict": verdict})
    FALSE.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    print(len(out), Counter(r["verdict"] for r in out))


def sample() -> None:
    if SHEET.exists():
        sys.exit(f"{SHEET.name} exists; redrawing would orphan its labels")
    rng, items = random.Random(13), []
    for row in read(ANSWERS):
        if row["kind"] == "arxiv_questions" and "error" not in row:
            items += [(row, s) for s in row["sentences"] if s["verdict"] != NO_CITATION]
    flagged = [i for i in items if i[1]["verdict"] != SUPPORTED]
    fine = [i for i in items if i[1]["verdict"] == SUPPORTED]
    chosen = (rng.sample(flagged, min(MAX_FLAGGED, len(flagged)))
              + rng.sample(fine, min(UNFLAGGED, len(fine))))
    rng.shuffle(chosen)
    with open(SHEET, "w", encoding="utf-8") as handle:
        for number, (row, s) in enumerate(chosen):
            handle.write(json.dumps({"id": number, "question": row["question"], "sentence": s["text"],
                                     "arxiv_ids": [p["arxiv_id"] for p in cited(row, s)]}) + "\n")
    VERDICTS.write_text(json.dumps({
        "verdicts": [s["verdict"] for _, s in chosen],
        "population": {"flagged": len(flagged), "unflagged": len(fine)}}))
    print(f"{len(chosen)} sentences to judge")  # the mix is not printed, to keep judging blind


def abstracts() -> dict[str, dict]:
    return {p["arxiv_id"]: p for r in read(ANSWERS) if "papers" in r for p in r["papers"]}


def label() -> None:
    keys = {"s": LABELS[0], "c": LABELS[1], "n": LABELS[2]}
    done = {r["id"] for r in read(LABELLED) if r["labeller"] == "human"} if LABELLED.exists() else set()
    papers, todo = abstracts(), [r for r in read(SHEET) if r["id"] not in done]
    print("Do the cited abstracts, taken together, back the sentence?\n"
          "s = supported, c = contradicted, n = not enough evidence, q = stop")
    for count, item in enumerate(todo, 1):
        print("\n" + "=" * 90 + f"\n[{count}/{len(todo)}]")
        for arxiv_id in item["arxiv_ids"]:
            print(papers[arxiv_id]["title"])
            print(textwrap.fill(clean_latex(papers[arxiv_id]["abstract"]), 90) + "\n")
        print(textwrap.fill("SENTENCE: " + item["sentence"], 90))
        while (key := input("\ns / c / n / q: ").strip().lower()) not in (*keys, "q"):
            pass
        if key == "q":
            break
        with open(LABELLED, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"id": item["id"], "label": keys[key],
                                     "labeller": "human"}) + "\n")


def share(hits: int, total: int) -> dict:
    """A proportion with an exact 95% interval, which stays honest when counts are tiny:
    0 out of 5 gives 0 to 0.52, not "exactly 0"."""
    if not total:
        return {"count": "0/0", "value": None, "interval": None}
    low, high = binomtest(hits, total).proportion_ci(method="exact")
    return {"count": f"{hits}/{total}", "value": round(hits / total, 3),
            "interval": [round(float(low), 3), round(float(high), 3)]}


def score() -> None:
    stored, labels = json.loads(VERDICTS.read_text()), {}
    for row in read(LABELLED):  # a human label always beats a model's
        if row["id"] not in labels or row["labeller"] == "human":
            labels[row["id"]] = row
    verdicts, rows = stored["verdicts"], sorted(labels)
    if len(rows) < len(verdicts):
        print(f"Only {len(rows)} of {len(verdicts)} sentences are labelled; scoring those.")
    truth = [labels[i]["label"] for i in rows]
    given = [verdicts[i] for i in rows]
    bad, flagged = np.array([t != SUPPORTED for t in truth]), np.array([g != SUPPORTED for g in given])
    result = {
        "labels_by": dict(Counter(labels[i]["labeller"] for i in rows)),
        "population": stored["population"],
        "flags_that_were_right": share(int((bad & flagged).sum()), int(flagged.sum())),
        "unflagged_sentences_that_were_unsupported": share(int((bad & ~flagged).sum()),
                                                           int((~flagged).sum())),
        "table": {f"{t} judged {g}": n for (t, g), n in sorted(Counter(zip(truth, given)).items())},
    }
    if FALSE.exists():
        usable = [r for r in read(FALSE) if r.get("really_false", True)]
        result["false_sentences"] = {"count": len(usable),
                                     "verdicts": dict(Counter(r["verdict"] for r in usable)),
                                     "caught": share(sum(r["verdict"] != SUPPORTED
                                                         for r in usable), len(usable))}
    save("answer_check", {"sheet": len(verdicts)}, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    {"generate": generate_all, "corrupt": corrupt, "sample": sample, "label": label,
     "score": score}[sys.argv[1]]()
