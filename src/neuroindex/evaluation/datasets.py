"""Benchmark loading and frozen query splits.

Splits live in eval_sets/splits.json, which is committed. Tuning code may only ask for
"train" or "dev"; asking for "test" needs final=True, so touching test data is
always a visible, deliberate act.

SciFact caution: BEIR's 300 "test" queries carry public labels, while SciFact's own test
labels are private. They are therefore the claims of SciFact's *dev* file, so stage 4 must
not tune the verifier on SciFact dev.

Shared-document caution for stage 2: 147 of SciFact's 300 test queries, and all 323 of
NFCorpus's, have a relevant document that is also relevant to an official training query.
That is harmless for picking a few search settings, but a reranker trained on those pairs
could memorise the documents. Filter such pairs out, or report results on unseen documents.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
SPLITS_FILE = ROOT / "eval_sets" / "splits.json"
NAMES = ("scifact", "nfcorpus", "litsearch")
SEED = 13

Qrels = dict[str, dict[str, int]]


@dataclass(frozen=True)
class Corpus:
    name: str
    doc_ids: list[str]
    texts: list[str]


@dataclass(frozen=True)
class QuerySet:
    dataset: str
    split: str
    queries: dict[str, str]
    qrels: Qrels


def join_text(title: str | None, body: str | None) -> str:
    """Title and abstract form one document: abstracts are short enough not to need chunking."""
    return f"{title or ''} {body or ''}".strip()


def load_corpus(name: str) -> Corpus:
    if name == "litsearch":
        files, id_col, body = "corpus_clean/*.parquet", "corpusid", "abstract"
    else:
        files, id_col, body = "corpus/*.parquet", "_id", "text"
    ids: list[str] = []
    texts: list[str] = []
    for path in sorted((RAW / name).glob(files)):
        # Column projection keeps LitSearch's full-paper text out of memory.
        for batch in pq.ParquetFile(path).iter_batches(4096, columns=[id_col, "title", body]):
            cols = batch.to_pydict()
            ids.extend(str(i) for i in cols[id_col])
            texts.extend(join_text(t, b) for t, b in zip(cols["title"], cols[body]))
    if not ids:
        raise FileNotFoundError(f"No corpus files for {name} under {RAW / name}")
    return Corpus(name, ids, texts)


def _read_qrels(path: Path) -> Qrels:
    qrels: Qrels = defaultdict(dict)
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])
    return dict(qrels)


def _load_all(name: str) -> tuple[dict[str, str], Qrels, dict[str, list[str]]]:
    """Return queries, qrels, and the split each source file assigns."""
    if name == "litsearch":
        rows = pq.read_table(next((RAW / name / "query").glob("*.parquet"))).to_pylist()
        queries = {str(i): r["query"] for i, r in enumerate(rows)}
        qrels = {}
        for i, r in enumerate(rows):
            ids = r["corpusids"]
            ids = json.loads(ids) if isinstance(ids, str) else ids
            qrels[str(i)] = {str(d): 1 for d in ids}
        return queries, qrels, {}
    table = pq.read_table(next((RAW / name / "queries").glob("*.parquet"))).to_pydict()
    queries = dict(zip(map(str, table["_id"]), table["text"]))
    qrels, official = {}, {}
    for path in sorted((RAW / f"{name}-qrels").glob("*.tsv")):
        part = _read_qrels(path)
        official[path.stem] = sorted(part, key=str)
        qrels.update(part)
    return queries, qrels, official


def group_by_shared_docs(qrels: Qrels) -> list[list[str]]:
    """Group queries that share any relevant document (connected components)."""
    parent = {q: q for q in qrels}

    def find(q: str) -> str:
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    owner: dict[str, str] = {}
    for q, docs in qrels.items():
        for d in docs:
            if d in owner:
                parent[find(q)] = find(owner[d])
            else:
                owner[d] = q
    groups = defaultdict(list)
    for q in qrels:
        groups[find(q)].append(q)
    return sorted(groups.values())


def split_grouped(qrels: Qrels, n_holdout: int, seed: int = SEED) -> tuple[list[str], list[str]]:
    """Return (holdout, rest). Queries sharing a relevant document stay on the same side."""
    groups = group_by_shared_docs(qrels)
    random.Random(seed).shuffle(groups)
    holdout, rest = [], []
    for group in groups:
        (holdout if len(holdout) + len(group) <= n_holdout else rest).extend(group)
    return sorted(holdout), sorted(rest)


def drop_repeated_queries(splits: dict[str, list[str]],
                          queries: dict[str, str]) -> dict[str, list[str]]:
    """Remove a query from train/dev if its text is in a later split. Test never changes."""
    seen: set[str] = set()
    kept = {}
    for split in reversed(splits):  # test first, then dev, then train
        texts = {q: queries[q].strip().lower() for q in splits[split]}
        kept[split] = [q for q in splits[split] if texts[q] not in seen]
        seen |= set(texts.values())
    return {split: kept[split] for split in splits}


def make_splits() -> dict[str, dict[str, list[str]]]:
    out = {}
    for name in NAMES:
        queries, qrels, official = _load_all(name)
        if name == "scifact":  # official train -> our train + dev; official test untouched
            dev, train = split_grouped({q: qrels[q] for q in official["train"]}, 200)
            out[name] = {"train": train, "dev": dev, "test": official["test"]}
        elif name == "nfcorpus":
            out[name] = {s: official[s] for s in ("train", "dev", "test")}
        else:  # LitSearch ships no split
            dev, test = split_grouped(qrels, 150)
            out[name] = {"dev": dev, "test": test}
        out[name] = drop_repeated_queries(out[name], queries)
    return out


def freeze_splits() -> None:
    if SPLITS_FILE.exists():
        raise FileExistsError(f"{SPLITS_FILE} is frozen; delete it by hand if you mean it")
    SPLITS_FILE.write_text(json.dumps(make_splits(), indent=1) + "\n", encoding="utf-8")


def load_splits() -> dict[str, dict[str, list[str]]]:
    return json.loads(SPLITS_FILE.read_text(encoding="utf-8"))


def load_queries(name: str, split: str, *, final: bool = False) -> QuerySet:
    if split == "test" and not final:
        raise PermissionError("Test split requested without final=True. Tune on dev instead.")
    queries, qrels, _ = _load_all(name)
    ids = load_splits()[name][split]
    return QuerySet(name, split, {q: queries[q] for q in ids}, {q: qrels[q] for q in ids})


if __name__ == "__main__":
    freeze_splits()
    for dataset, parts in load_splits().items():
        print(dataset, {k: len(v) for k, v in parts.items()})
