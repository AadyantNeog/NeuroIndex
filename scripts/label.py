"""Blind relevance labelling for the arXiv question set.

  python scripts/label.py judge 10000   # label the pooled results (stop any time with q)
  python scripts/label.py score 10000   # score each system on the labels
  python scripts/label.py review 50     # check a random sample of a model's labels yourself
  python scripts/label.py export 10000 DIR     # write unlabelled pairs as batches for a model
  python scripts/label.py import DIR LABELLER  # read its grades back, recorded under its name

Add --rerank to include the full system with its reranker among the systems compared.

Write one question per line in eval_sets/arxiv_questions.txt *before* looking at any search
results, otherwise the questions drift towards what the system already does well.

Judging pools the top 10 from BM25, dense and hybrid search, removes duplicates, shuffles
them, and never says which system found a paper.

Every label records who made it. A human label always overrides a model's label.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import sys
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from neuroindex.evaluation.metrics import paired_bootstrap, per_query
from neuroindex.evaluation.record import save

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "eval_sets" / "arxiv_questions.txt"
LABELS = ROOT / "eval_sets" / "arxiv_labels.jsonl"
POOL = 10
HUMAN = "human"
RERANK = "--rerank" in sys.argv  # also pool and score the full system with the reranker
GRADES = {"0": "not relevant", "1": "partly: related, but does not answer it",
          "2": "relevant: directly addresses it"}


def read_questions() -> dict[str, str]:
    lines = QUESTIONS.read_text(encoding="utf-8").splitlines() if QUESTIONS.exists() else []
    texts = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    if not texts:
        sys.exit(f"Write your questions in {QUESTIONS} first, one per line.")
    # The id comes from the wording, so reordering the file never detaches labels.
    return {hashlib.sha1(t.encode()).hexdigest()[:10]: t for t in texts}


def read_label_rows() -> dict[tuple[str, str], dict]:
    """One row per (question, paper). Later lines correct earlier ones, except that a model
    never overrides a human."""
    rows: dict[tuple[str, str], dict] = {}
    if LABELS.exists():
        for line in LABELS.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["question_id"], row["arxiv_id"])
            if key in rows and rows[key]["labeller"] == HUMAN != row["labeller"]:
                continue
            rows[key] = row
    return rows


def read_labels() -> dict[str, dict[str, int]]:
    labels: dict[str, dict[str, int]] = {}
    for (qid, arxiv_id), row in read_label_rows().items():
        labels.setdefault(qid, {})[arxiv_id] = row["grade"]
    return labels


def append_label(qid: str, question: str, arxiv_id: str, grade: int, labeller: str) -> None:
    with open(LABELS, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"question_id": qid, "question": question, "arxiv_id": arxiv_id,
                                 "grade": grade, "labeller": labeller}) + "\n")


def pool(rankings: dict[str, list[list[int]]], row: int, question_id: str) -> list[int]:
    found = {int(d) for ranked in rankings.values() for d in ranked[row][:POOL] if d >= 0}
    order = sorted(found)
    random.Random(question_id).shuffle(order)
    return order


def papers(positions: list[int]) -> dict[int, tuple[str, str, str]]:
    con = sqlite3.connect(ROOT / "data" / "arxiv.sqlite")
    marks = ",".join("?" * len(positions))
    rows = con.execute(f"SELECT pos, arxiv_id, title, abstract FROM papers WHERE pos IN ({marks})",
                       positions).fetchall()
    con.close()
    return {r[0]: r[1:] for r in rows}


def rank(size: int, questions: dict[str, str]):
    from neuroindex.retrieval.engine import Engine  # slow import, only when needed
    # Exact search, so labels and scores do not depend on index settings.
    engine, texts = Engine(size, search_on="cpu"), list(questions.values())
    if not RERANK:
        return engine.rank_all(texts, POOL)
    from neuroindex.search import SearchEngine
    config = yaml.safe_load((ROOT / "configs" / "stage2.yaml").read_text())
    ranked = engine.rank_all(texts, max(POOL, config["depth"]))
    from neuroindex.rerank.cross_encoder import CrossEncoder, blend
    model = CrossEncoder(ROOT / "data" / "models" / config["model"])
    fetch = SearchEngine(engine, None)._papers
    after = []
    for text, found in zip(texts, ranked["hybrid"]):
        info = fetch(found.tolist())
        scores = model.score([text] * len(found), [info[d][3] for d in found.tolist()])
        after.append(blend(found[None, :], scores[None, :], config["depth"], config["weight"])[0])
    return {**{name: found[:, :POOL] for name, found in ranked.items()},
            "reranked": np.array(after)[:, :POOL]}


def unlabelled(size: int) -> list[tuple[str, str, str, str, str]]:
    """(question id, question, arXiv id, title, abstract) for every pooled pair without a label."""
    questions, labels = read_questions(), read_labels()
    rankings = rank(size, questions)
    todo = []
    for row, (qid, text) in enumerate(questions.items()):
        order = pool(rankings, row, qid)
        info = papers(order)
        todo += [(qid, text, *info[p]) for p in order if info[p][0] not in labels.get(qid, {})]
    return todo


def judge(size: int) -> None:
    ask(unlabelled(size))


def ask(todo: list[tuple[str, str, str, str, str]]) -> None:
    print(f"{len(todo)} papers to judge. Keys: "
          + ", ".join(f"{k} = {v}" for k, v in GRADES.items()) + ", q = stop\n")
    for done, (qid, text, arxiv_id, title, abstract) in enumerate(todo, 1):
        print("=" * 90 + f"\n[{done}/{len(todo)}] QUESTION: {text}\n\n{title}  ({arxiv_id})")
        print(textwrap.fill(abstract, 90))
        while (key := input("\n0 / 1 / 2 / q: ").strip().lower()) not in (*GRADES, "q"):
            pass
        if key == "q":
            break
        append_label(qid, text, arxiv_id, int(key), HUMAN)


def export(size: int, folder: Path, questions_per_batch: int = 10) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    todo = unlabelled(size)
    order = list(dict.fromkeys(item[0] for item in todo))
    for number, start in enumerate(range(0, len(order), questions_per_batch), 1):
        lines = []
        for qid in order[start:start + questions_per_batch]:
            items = [item for item in todo if item[0] == qid]
            lines.append(f"\n######## QUESTION {qid}: {items[0][1]}\n")
            lines += [f"[{qid} {arxiv_id}] {title}\n{abstract}\n"
                      for _, _, arxiv_id, title, abstract in items]
        (folder / f"batch_{number}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(todo)} pairs for {len(order)} questions in {folder}")


def import_grades(folder: Path, labeller: str) -> None:
    """Read grades_*.txt lines of the form 'question_id arxiv_id grade'. All or nothing."""
    if labeller == HUMAN:
        sys.exit("Imported grades are not human labels. Use judge for those.")
    expected = {}
    for path in sorted(folder.glob("batch_*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if match := re.match(r"\[([0-9a-f]{10}) (\S+)\] ", line):
                expected[match[1], match[2]] = None
    for path in sorted(folder.glob("grades_*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            qid, arxiv_id, grade = line.split()
            if (qid, arxiv_id) not in expected or grade not in GRADES:
                sys.exit(f"{path.name}: unexpected line {line!r}")
            if expected[qid, arxiv_id] not in (None, int(grade)):
                sys.exit(f"{path.name}: conflicting grades for {qid} {arxiv_id}")
            expected[qid, arxiv_id] = int(grade)
    if missing := [key for key, grade in expected.items() if grade is None]:
        sys.exit(f"{len(missing)} pairs have no grade, first: {missing[0]}")
    questions = read_questions()
    for (qid, arxiv_id), grade in expected.items():
        append_label(qid, questions[qid], arxiv_id, grade, labeller)
    print(f"Imported {len(expected)} grades from {labeller}")


def summarise(qrels: dict[str, dict[str, int]], runs: dict[str, dict]) -> dict:
    scores = {system: per_query(qrels, {q: run[q] for q in qrels}) for system, run in runs.items()}
    pairs = [("bm25", "dense"), ("bm25", "hybrid"), ("dense", "hybrid")]
    if "reranked" in runs:
        pairs.append(("hybrid", "reranked"))
    return {
        "questions": len(qrels),
        "systems": {s: {m: round(float(v[m].mean()), 4) for m in ("nDCG@10", "MRR@10")}
                    for s, v in scores.items()},
        "ndcg10_change": {f"{b} vs {a}": paired_bootstrap(scores[a]["nDCG@10"],
                                                          scores[b]["nDCG@10"])
                          for a, b in pairs},
    }


def review(count: int) -> None:
    """Judge a random sample of model labels without seeing them, then report agreement."""
    everything = [json.loads(line) for line in LABELS.read_text(encoding="utf-8").splitlines()]
    model = {(r["question_id"], r["arxiv_id"]): r for r in everything if r["labeller"] != HUMAN}
    human = {(r["question_id"], r["arxiv_id"]): r for r in everything if r["labeller"] == HUMAN}
    sample = random.Random(count).sample(sorted(model), min(count, len(model)))
    con = sqlite3.connect(ROOT / "data" / "arxiv.sqlite")
    todo = [(qid, model[qid, doc]["question"], doc, *con.execute(
        "SELECT title, abstract FROM papers WHERE arxiv_id = ?", (doc,)).fetchone())
        for qid, doc in sample if (qid, doc) not in human]
    con.close()
    ask(todo)
    human = {key: row for key, row in read_label_rows().items() if row["labeller"] == HUMAN}
    both = [(human[k]["grade"], model[k]["grade"]) for k in sample if k in human]
    if both:
        same = sum(h == m for h, m in both)
        strict = sum((h == 2) == (m == 2) for h, m in both)
        print(f"\nYou judged {len(both)}. Same grade: {same}/{len(both)}. "
              f"Same on 'directly relevant or not': {strict}/{len(both)}.")


def score(size: int) -> None:
    questions, labels = read_questions(), read_labels()
    rankings = rank(size, questions)
    runs: dict[str, dict] = {system: {} for system in rankings}
    qrels, unjudged, no_answer = {}, 0, 0
    con = sqlite3.connect(ROOT / "data" / "arxiv.sqlite")
    in_index = {r[0] for r in con.execute("SELECT arxiv_id FROM papers WHERE pos < ?", (size,))}
    con.close()
    for row, qid in enumerate(questions):
        info = papers(pool(rankings, row, qid))
        judged = labels.get(qid, {})
        unjudged += sum(v[0] not in judged for v in info.values())
        relevant = {d: g for d, g in judged.items() if g > 0 and d in in_index}
        if not relevant:
            no_answer += 1
            continue
        qrels[qid] = relevant
        for system, ranked in rankings.items():
            runs[system][qid] = {info[int(p)][0]: float(POOL - i)
                                 for i, p in enumerate(ranked[row]) if p >= 0}
    if unjudged:
        sys.exit(f"{unjudged} results at {size:,} papers have no label yet. Run judge first: "
                 "unlabelled papers would otherwise count as irrelevant.")
    if not qrels:
        sys.exit("No question has a relevant paper yet, so there is nothing to score.")
    # Judges agree well on "directly relevant" and poorly on "partly", so also report a strict
    # version in which only directly relevant papers count.
    strict = {q: {d: 1 for d, g in docs.items() if g == 2} for q, docs in qrels.items()}
    used = [row for key, row in read_label_rows().items() if key[0] in questions]
    result = {"labels_by": dict(Counter(row["labeller"] for row in used)),
              "questions_without_a_relevant_paper": no_answer,
              "graded": summarise(qrels, runs),
              "strict": summarise({q: docs for q, docs in strict.items() if docs}, runs)}
    save(f"arxiv_questions_{size}{'_reranked' if RERANK else ''}", {"papers": size, "pool_depth": POOL}, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    command, *args = (a for a in sys.argv[1:] if a != "--rerank")
    if command == "import":
        import_grades(Path(args[0]), args[1])
    elif command == "export":
        export(int(args[0]), Path(args[1]))
    else:
        {"judge": judge, "score": score, "review": review}[command](int(args[0]))
