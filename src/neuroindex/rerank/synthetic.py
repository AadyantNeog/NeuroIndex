"""Write training queries for arXiv papers with a local language model.

There is almost no leak-free labelled data for scientific search, so each sampled paper gets three
queries that it should answer. Papers are excluded if they appear in LitSearch (a test benchmark)
or among the first 10,000, which the arXiv question set is scored on.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "rerank" / "synthetic.jsonl"
FIRST, LAST = 10_000, 100_000  # after the evaluation papers, inside the 100k index
MODEL = "qwen3.5:4b"
STYLES = ("question", "keywords", "plain")
PROMPT = """You write search queries that a researcher might type to find a paper, given its title \
and abstract.
Write three different queries this paper would be a good answer to:
- "question": a natural question about the problem or method, 8 to 20 words
- "keywords": a short technical phrase, 3 to 7 words
- "plain": the idea described in everyday words, avoiding the paper's own technical terms, \
6 to 16 words
Never copy the title, never use the paper's system name or acronym, never say "this paper". \
Describe the topic so that similar papers could also match."""
SCHEMA = {"type": "object", "properties": {s: {"type": "string"} for s in STYLES},
          "required": list(STYLES)}


def normalise(title: str) -> str:
    return re.sub(r"\W+", "", title.lower())


def litsearch_titles() -> set[str]:
    files = (ROOT / "data" / "raw" / "litsearch" / "corpus_clean").glob("*.parquet")
    return {normalise(t) for f in files
            for t in pq.read_table(f, columns=["title"])["title"].to_pylist() if t}


def eligible_papers() -> list[tuple[int, str, str]]:
    con = sqlite3.connect(ROOT / "data" / "arxiv.sqlite")
    rows = con.execute("SELECT pos, title, abstract FROM papers WHERE pos >= ? AND pos < ? "
                       "ORDER BY pos", (FIRST, LAST)).fetchall()
    con.close()
    held_out = litsearch_titles()
    return [r for r in rows if normalise(r[1]) not in held_out]


def usable(query: str, title: str) -> bool:
    """Reject queries that copy the title or name the paper's system: they are too easy."""
    words = query.split()
    if not 2 <= len(words) <= 30 or "this paper" in query.lower():
        return False
    system = title.split(":")[0].strip() if ":" in title else ""
    if system and len(system.split()) <= 2 and system.lower() in query.lower():
        return False
    return normalise(query) not in normalise(title) and normalise(title) not in normalise(query)


def ask(url: str, title: str, abstract: str) -> dict[str, str]:
    body = {"model": MODEL, "stream": False, "think": False, "format": SCHEMA, "keep_alive": "10m",
            "options": {"temperature": 0.7, "seed": 13, "num_ctx": 2048, "num_predict": 160},
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user",
                          "content": f"Title: {title}\nAbstract: {abstract[:2500]}"}]}
    request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(json.load(response)["message"]["content"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=int, default=4000)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = OUT.read_text(encoding="utf-8").splitlines() if OUT.exists() else []
    done = {json.loads(line)["pos"] for line in lines}
    todo = [p for p in eligible_papers()[:args.papers] if p[0] not in done]
    print(f"{len(done)} papers done, {len(todo)} to go", flush=True)

    def one(paper):
        pos, title, abstract = paper
        try:
            made = ask(args.url, title, abstract)
        except (OSError, ValueError, KeyError) as error:  # skipped now, retried on the next run
            return pos, None, repr(error)
        return pos, {s: made[s].strip() for s in STYLES if usable(made.get(s, ""), title)}, None

    began, failed = time.perf_counter(), 0
    with ThreadPoolExecutor(args.workers) as pool, open(OUT, "a", encoding="utf-8") as handle:
        for count, (pos, queries, error) in enumerate(pool.map(one, todo), 1):
            if queries is None:
                failed += 1
                if failed > 50:
                    raise RuntimeError(f"Too many failures, last: {error}")
                continue
            handle.write(json.dumps({"pos": pos, "queries": queries}) + "\n")
            if count % 200 == 0:
                handle.flush()
                rate = count / (time.perf_counter() - began)
                print(f"{count}/{len(todo)} at {rate:.2f} papers/s, {failed} failed", flush=True)
    print(f"finished, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
