"""SciFact as (claim, abstract) pairs with one of three labels.

An abstract the claim's source cited but in which annotators found no evidence is NOT_ENOUGH.
Those are hard cases: right topic, no proof, much like a wrongly cited generated sentence.

Splits reuse the frozen retrieval splits. Our train and dev both come from SciFact's train file.
Our test is SciFact's public dev file, because its real test labels are private.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache

from neuroindex.evaluation import datasets as ds

SUPPORTED, CONTRADICTED, NOT_ENOUGH = "supported", "contradicted", "not_enough"
LABELS = (SUPPORTED, CONTRADICTED, NOT_ENOUGH)
FOLDER = ds.RAW / "scifact-claims"
_FROM_SCIFACT = {"SUPPORT": SUPPORTED, "CONTRADICT": CONTRADICTED}


@dataclass(frozen=True)
class Pair:
    claim_id: str
    claim: str
    doc_id: int
    title: str
    sentences: tuple[str, ...]
    label: str
    evidence: tuple[int, ...]  # sentences annotators marked as evidence; empty for NOT_ENOUGH


def _read(name: str) -> list[dict]:
    lines = (FOLDER / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@cache
def _documents() -> dict[int, dict]:
    return {d["doc_id"]: d for d in _read("corpus")}


def load_pairs(split: str, *, final: bool = False) -> list[Pair]:
    if split == "test" and not final:
        raise PermissionError("Test claims requested without final=True. Tune on dev instead.")
    claims = {str(c["id"]): c for c in _read("claims_dev" if split == "test" else "claims_train")}
    pairs = []
    for claim_id in ds.load_splits()["scifact"][split]:
        claim = claims[claim_id]
        for doc_id in sorted({int(d) for d in claim["evidence"]} | set(claim["cited_doc_ids"])):
            found = claim["evidence"].get(str(doc_id), [])
            document = _documents()[doc_id]
            pairs.append(Pair(
                claim_id, claim["claim"].strip(), doc_id, document["title"].strip(),
                tuple(s.strip() for s in document["abstract"]),
                _FROM_SCIFACT[found[0]["label"]] if found else NOT_ENOUGH,
                tuple(sorted({i for rationale in found for i in rationale["sentences"]}))))
    return pairs


def seen_documents() -> set[int]:
    """Abstracts that occur in train or dev. Test pairs outside this set are the fairer test."""
    return {p.doc_id for split in ("train", "dev") for p in load_pairs(split)}
