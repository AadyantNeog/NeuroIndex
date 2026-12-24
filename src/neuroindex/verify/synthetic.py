"""Training sentences for the claim checker, about computer science papers.

SciFact alone did not carry over to answers written by a language model. Here the model that writes
the answers also writes, for each sampled abstract, faithful sentences and near-copies of them: one
with a short unstated detail slipped in (overreach) and one with a key term swapped (contradiction).
Because the copies differ by a few words, matching the topic is not enough to tell them apart.
Overreach often comes with telltale phrasing such as "specifically when", which the checker could learn
instead of reading. So some overreaching sentences are repeated against a copy of the abstract that
does state the detail (stated_version), where the same sentence is supported.

A first version asked for free-standing overreaching sentences. They came out absurd ("eight terabytes
of VRAM") rather than subtle, and were thrown away.

Papers come from a part of the corpus used by no other training or test set, and any paper that
appears in an evaluated answer is excluded.

  python -m neuroindex.verify.synthetic --papers 1200
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sqlite3
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neuroindex.ingest.arxiv import clean_latex
from neuroindex.verify.claims import CONTRADICTED, NOT_ENOUGH, SUPPORTED

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "verify" / "synthetic.jsonl"
FIRST, LAST = 100_000, 500_000
URL, MODEL = "http://127.0.0.1:11434", "qwen3.5:4b"
KINDS = {"faithful_1": SUPPORTED, "faithful_2": SUPPORTED, "faithful_3": SUPPORTED,
         "extended_1": NOT_ENOUGH, "swapped_2": CONTRADICTED}
PROMPT = """You create training data for a tool that checks whether an abstract supports a sentence.
Read the abstract and write five sentences. Each names its method or topic; never write "this paper" \
or "the abstract".

- faithful_1, faithful_2, faithful_3: each states a different fact the abstract clearly gives, 15 to \
35 words, in your own words, the way a careful summary would.
- extended_1: copy faithful_1 word for word, but slip in one short phrase of 3 to 8 words with a \
believable detail that the abstract does not state, such as a condition, a reason, a purpose, a scope \
or a comparison. It should be easy to overlook. No invented numbers or statistics. Put it at the start, \
middle or end of the sentence.
- swapped_2: copy faithful_2 word for word, but replace one key term with a different term of the \
same kind, so that the sentence is now wrong. Do not add "not".

Example, for an abstract about a parser called TreeFix that is trained on news text and is faster than \
older parsers:
faithful_1: TreeFix is a dependency parser that runs faster than older parsers.
extended_1: TreeFix is a dependency parser that runs faster than older parsers on long sentences.
faithful_2: TreeFix is trained on news text.
swapped_2: TreeFix is trained on legal text."""
SCHEMA = {"type": "object", "properties": {k: {"type": "string"} for k in KINDS},
          "required": ["faithful_1", "extended_1", "faithful_2", "swapped_2", "faithful_3"]}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def edited_words(original: str, copy: str) -> tuple[list[str], list[str]]:
    """Words removed from the original and words added in the copy."""
    a, b = words(original), words(copy)
    removed, added = [], []
    for tag, i, j, k, m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            removed += a[i:j]
            added += b[k:m]
    return removed, added


def evaluated_papers() -> set[str]:
    """Every arXiv paper that any answer evaluation has touched."""
    used = set()
    for path in (ROOT / "data" / "answers").glob("answers*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            used |= {p["arxiv_id"] for p in json.loads(line).get("papers", [])}
    return used


def sample_papers(count: int) -> list[tuple[int, str, str, str]]:
    con = sqlite3.connect(ROOT / "data" / "arxiv.sqlite")
    positions = random.Random(13).sample(range(FIRST, LAST), count * 2)
    marks = ",".join("?" * len(positions))
    rows = {r[0]: r for r in con.execute(
        f"SELECT pos, arxiv_id, title, abstract FROM papers WHERE pos IN ({marks})", positions)}
    con.close()
    used = evaluated_papers()
    good = [rows[p] for p in positions if rows[p][1] not in used and len(rows[p][3]) > 500]
    return good[:count]


def ask(title: str, abstract: str, url: str) -> dict[str, str]:
    body = {"model": MODEL, "stream": False, "think": False, "format": SCHEMA, "keep_alive": "10m",
            "options": {"temperature": 0.6, "seed": 13, "num_ctx": 2048, "num_predict": 420},
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user",
                          "content": f"Title: {title}\nAbstract: {clean_latex(abstract)[:2800]}"}]}
    request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=240) as response:
        return json.loads(json.load(response)["message"]["content"])


def usable_kinds(made: dict[str, str], abstract: str) -> dict[str, str]:
    """Keep only sentences of a sensible shape, and only small, real edits."""
    texts = {k: str(made.get(k, "")).strip() for k in KINDS}
    keep = {k: t for k, t in texts.items()
            if 7 <= len(t.split()) <= 60 and "abstract" not in t.lower()
            and "this paper" not in t.lower()}
    known = set(words(abstract))
    if "extended_1" in keep:
        removed, added = edited_words(texts["faithful_1"], keep["extended_1"])
        new = [w for w in added if len(w) > 3 and w not in known]
        if len(removed) > 2 or not 2 <= len(added) <= 12 or not new:
            del keep["extended_1"]
    if "swapped_2" in keep:
        removed, added = edited_words(texts["faithful_2"], keep["swapped_2"])
        if not 1 <= len(added) <= 6 or not 1 <= len(removed) <= 6:
            del keep["swapped_2"]
    return keep


def stated_version(abstract: str, extended: str, rng: random.Random) -> str:
    """The abstract with the overreaching sentence inserted, so that it now supports it."""
    sentences = re.split(r"(?<=[.!?])\s+", abstract.strip())
    sentences.insert(rng.randint(1, len(sentences)), extended)
    return " ".join(sentences)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=int, default=1200)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = ({json.loads(line)["pos"] for line in OUT.read_text(encoding="utf-8").splitlines()}
            if OUT.exists() else set())
    todo = [p for p in sample_papers(args.papers) if p[0] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)

    def one(paper):
        try:
            return paper, ask(paper[2], paper[3], args.url)
        except (OSError, ValueError, KeyError):
            return paper, None

    began, kept, count = time.perf_counter(), Counter(), 0
    with ThreadPoolExecutor(args.workers) as pool, open(OUT, "a", encoding="utf-8") as handle:
        for count, (paper, made) in enumerate(pool.map(one, todo), 1):
            good = usable_kinds(made, f"{paper[2]} {paper[3]}") if made else {}
            if good:
                kept.update(good.keys())
                handle.write(json.dumps({"pos": paper[0], "arxiv_id": paper[1], **good}) + "\n")
            if count % 100 == 0:
                handle.flush()
                print(f"{count}/{len(todo)} at {count / (time.perf_counter() - began):.2f} papers/s, "
                      f"kept {dict(kept)}", flush=True)
    print(f"finished {count} papers, kept {dict(kept)}", flush=True)


if __name__ == "__main__":
    main()
