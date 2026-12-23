"""Turn the arXiv metadata snapshot into a clean, ordered SQLite corpus.

Papers are ordered by a hash of their arXiv id. The first 10k are therefore a random sample,
and every smaller subset sits inside every larger one, so papers judged at 10k are
still present at 500k.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "arxiv" / "data"
DB = ROOT / "data" / "arxiv.sqlite"
COLUMNS = ["id", "title", "abstract", "categories", "comments", "update_date"]
MIN_ABSTRACT_CHARS = 100

_ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303",
            "=": "\u0304", ".": "\u0307", "c": "\u0327", "v": "\u030c", "u": "\u0306",
            "H": "\u030b"}
_ACCENT_SYMBOL = re.compile(r"\{?\\(['`^\"~=.])\s*\{?\\?([A-Za-z])\}?\}?")
_ACCENT_LETTER = re.compile(r"\{?\\([cvuH])(?:\s*\{([A-Za-z])\}|\s+([A-Za-z])\b)\}?")
_DROP = re.compile(r"\\(?:cite[a-z]*|ref|label|footnote)\*?(?:\[[^\]]*\])?\{[^{}]*\}")
_WRAPPER = re.compile(r"\\(?:text[a-z]*|emph|math[a-z]*|url|href|operatorname|boldsymbol|bm)"
                      r"\*?\{([^{}]*)\}")
_COMMAND = re.compile(r"\\([A-Za-z]+)")
_WITHDRAWN = re.compile(r"^\W*(?:this|the)\s+(?:paper|article|submission|manuscript|work|note)"
                        r"\b[^.]{0,80}\bwithdrawn\b|^\W*withdrawn\b", re.IGNORECASE)
_WITHDRAWN_COMMENT = re.compile(r"\bwithdrawn\b", re.IGNORECASE)


def clean_latex(text: str) -> str:
    """Make LaTeX searchable: 'Erd\\H{o}s' -> 'Erdős', '$\\alpha$-divergence' -> 'alpha-divergence'.

    This is deliberately light. The untouched abstract is stored alongside for display.
    """
    def symbol(m: re.Match) -> str:
        return unicodedata.normalize("NFC", m[2] + _ACCENTS[m[1]])

    def letter(m: re.Match) -> str:
        return unicodedata.normalize("NFC", (m[2] or m[3]) + _ACCENTS[m[1]])

    if "\\" in text:
        text = _ACCENT_LETTER.sub(letter, _ACCENT_SYMBOL.sub(symbol, text))
        text = _DROP.sub(" ", text)
        for _ in range(3):  # wrappers can be nested
            text = _WRAPPER.sub(r"\1", text)
        text = re.sub(r"\\([%&_#$])", r"\1", text)
        text = _COMMAND.sub(r"\1 ", text)
    text = re.sub(r"\${1,2}([^$]+)\${1,2}", r"\1", text)  # paired maths delimiters; keeps "$5"
    text = re.sub(r"[{}\\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def is_withdrawn(abstract: str, comments: str | None) -> bool:
    return bool(_WITHDRAWN.search(abstract) or _WITHDRAWN_COMMENT.search(comments or ""))


def in_scope(categories: str) -> bool:
    """Computer science or statistical ML as the *primary* (first-listed) category."""
    primary = categories.split()[0]
    return primary.startswith("cs.") or primary == "stat.ML"


def order_key(arxiv_id: str) -> str:
    return hashlib.sha1(f"neuroindex-13:{arxiv_id}".encode()).hexdigest()


def read_shard(path: Path) -> tuple[list[tuple], Counter]:
    rows, stats = [], Counter()
    for batch in pq.ParquetFile(path).iter_batches(20_000, columns=COLUMNS):
        stats["snapshot"] += len(batch)
        batch = batch.filter(pc.match_substring_regex(batch["categories"], r"^(cs\.|stat\.ML)"))
        for r in batch.to_pylist():
            if not in_scope(r["categories"]):
                continue
            stats["in_scope"] += 1
            raw = re.sub(r"\s+", " ", r["abstract"] or "").strip()
            if is_withdrawn(raw, r["comments"]):
                stats["dropped_withdrawn"] += 1
            elif len(raw) < MIN_ABSTRACT_CHARS:
                stats["dropped_short"] += 1
            else:
                title = clean_latex(r["title"] or "")
                rows.append((order_key(r["id"]), r["id"], title, raw,
                             f"{title} {clean_latex(raw)}", r["categories"],
                             str(r["update_date"])[:10]))
    return rows, stats


def ingest(limit: int, db: Path = DB, workers: int = 4) -> dict:
    if db.exists():
        raise FileExistsError(f"{db} exists; delete it by hand to re-ingest")
    shards = sorted(RAW.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No arXiv shards under {RAW}")
    rows, stats = [], Counter()
    with ProcessPoolExecutor(workers) as pool:
        for part, part_stats in pool.map(read_shard, shards):
            rows += part
            stats += part_stats
    rows.sort()
    seen_ids, seen_texts, kept = set(), set(), []
    for row in rows:
        fingerprint = hashlib.sha1(re.sub(r"\W+", "", row[4].lower()).encode()).digest()
        if row[1] in seen_ids or fingerprint in seen_texts:
            stats["dropped_duplicate"] += 1
            continue
        seen_ids.add(row[1])
        seen_texts.add(fingerprint)
        kept.append(row)
    stats["usable"] = len(kept)
    kept = kept[:limit]
    stats["stored"] = len(kept)

    partial = db.with_suffix(".partial")
    partial.unlink(missing_ok=True)
    con = sqlite3.connect(partial)
    con.execute("CREATE TABLE papers (pos INTEGER PRIMARY KEY, arxiv_id TEXT UNIQUE NOT NULL, "
                "title TEXT, abstract TEXT, search_text TEXT, categories TEXT, updated TEXT)")
    con.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?)",
                    ((i, *row[1:]) for i, row in enumerate(kept)))
    con.commit()
    con.close()
    partial.rename(db)  # a crash part-way never leaves a half-filled database behind
    return dict(stats)


def load_texts(limit: int, db: Path = DB) -> tuple[list[str], list[str]]:
    con = sqlite3.connect(db)
    rows = con.execute("SELECT arxiv_id, search_text FROM papers WHERE pos < ? ORDER BY pos",
                       (limit,)).fetchall()
    con.close()
    if len(rows) < limit:
        raise ValueError(f"Asked for {limit} papers but the database holds {len(rows)}")
    return [r[0] for r in rows], [r[1] for r in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=500_000)
    result = ingest(parser.parse_args().limit)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "ingest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
