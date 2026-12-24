"""Fine-tune the claim checker on SciFact training claims."""

from __future__ import annotations

import json
import random
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from neuroindex.ingest.arxiv import clean_latex, order_key
from neuroindex.verify.checker import MAX_TOKENS, ClaimChecker, windows
from neuroindex.verify.claims import LABELS, NOT_ENOUGH, SUPPORTED, Pair, load_pairs
from neuroindex.verify.synthetic import KINDS, OUT, stated_version

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "data" / "models"


@dataclass(frozen=True)
class Settings:
    name: str
    evidence_only: bool = False  # also train on just the sentences annotators marked
    evidence_removed: bool = False  # and on the abstract without them, as NOT_ENOUGH
    other_abstracts: float = 0.0  # share of claims also paired with an unrelated abstract
    computer_science: bool = False  # add sentences about arXiv papers (see synthetic.py)
    scifact_copies: int = 1  # repeat SciFact so the larger synthetic set does not drown it out
    epochs: int = 4
    learning_rate: float = 2e-5
    batch: int = 8  # 16 overflows 8 GB of GPU memory and crawls
    group_lengths: bool = False  # batch similar lengths together: less padding, faster
    seed: int = 13


def examples(pairs: list[Pair], settings: Settings) -> list[tuple[str, str, str]]:
    """(premise, claim, label). Extra examples only ever reuse the training pairs given."""
    rng, out = random.Random(settings.seed), []
    for pair in pairs:
        out.append((windows(pair.title, pair.sentences, None)[0], pair.claim, pair.label))
        if pair.evidence and settings.evidence_only:
            out.append((" ".join(pair.sentences[i] for i in pair.evidence), pair.claim, pair.label))
        rest = [s for i, s in enumerate(pair.sentences) if i not in pair.evidence]
        # The title often states the finding, so it is left out here.
        if pair.evidence and settings.evidence_removed and len(rest) >= 3:
            out.append((" ".join(rest), pair.claim, NOT_ENOUGH))
        if rng.random() < settings.other_abstracts:
            other = rng.choice([p for p in pairs if p.claim_id != pair.claim_id
                                and p.doc_id != pair.doc_id])
            out.append((windows(other.title, other.sentences, None)[0], pair.claim, NOT_ENOUGH))
    return out


def synthetic_rows(split: str) -> list[dict]:
    """Rows written by synthetic.py with their abstracts. One paper in ten is held out for dev."""
    rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if (int(order_key(r["arxiv_id"])[:8], 16) % 10 == 0) == (split == "dev")]
    con = sqlite3.connect(ROOT / "data" / "arxiv.sqlite")
    for row in rows:
        title, abstract = con.execute("SELECT title, abstract FROM papers WHERE pos = ?",
                                      (row["pos"],)).fetchone()
        row["title"], row["abstract"] = title, clean_latex(abstract)
    con.close()
    return rows


def synthetic_examples(rows: list[dict], seed: int) -> list[tuple[str, str, str, str]]:
    """(premise, claim, label, kind). "stated" repeats an overreaching sentence against an abstract
    that does state the detail, so wording alone never gives the label away."""
    rng, out = random.Random(seed), []
    for row in rows:
        premise = f"{row['title']} {row['abstract']}"
        out += [(premise, row[kind], label, kind) for kind, label in KINDS.items() if kind in row]
        if "extended_1" in row:
            changed = stated_version(row["abstract"], row["extended_1"], rng)
            out.append((f"{row['title']} {changed}", row["extended_1"], SUPPORTED, "stated"))
        if "faithful_3" in row and rng.random() < 0.2:
            other = rng.choice(rows)
            if other is not row:
                out.append((f"{other['title']} {other['abstract']}", row["faithful_3"], NOT_ENOUGH,
                            "unrelated"))
    return out


def grouped_by_length(data: list, batch: int, rng: random.Random, pool: int = 16) -> list:
    """Sort by length inside small shuffled pools, then shuffle the batches."""
    batches = []
    for start in range(0, len(data), batch * pool):
        part = sorted(data[start:start + batch * pool], key=lambda e: len(e[0]))
        batches += [part[i:i + batch] for i in range(0, len(part), batch)]
    # The short batch, if any, stays last so that every other batch is full.
    full = [b for b in batches if len(b) == batch]
    rng.shuffle(full)
    return [e for b in full + [b for b in batches if len(b) != batch] for e in b]


def train(settings: Settings, after_epoch=None) -> tuple[ClaimChecker, dict]:
    """Fine-tune and return the checker. after_epoch(checker, epoch) is called for monitoring."""
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    rng, checker = random.Random(settings.seed), ClaimChecker()
    model, data = checker.model, examples(load_pairs("train"), settings) * settings.scifact_copies
    if settings.computer_science:
        data += [e[:3] for e in synthetic_examples(synthetic_rows("train"), settings.seed)]
    column = {label: checker.columns[i] for i, label in enumerate(LABELS)}
    steps = settings.epochs * -(-len(data) // settings.batch)
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=0.01)
    warm = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    began = time.perf_counter()
    for epoch in range(1, settings.epochs + 1):
        model.train()
        rng.shuffle(data)
        if settings.group_lengths:
            data = grouped_by_length(data, settings.batch, rng)
        for start in range(0, len(data), settings.batch):
            part = data[start:start + settings.batch]
            tokens = checker.tokenizer([p for p, _, _ in part], [c for _, c, _ in part],
                                       truncation="only_first", max_length=MAX_TOKENS,
                                       padding=True, return_tensors="pt").to("cuda")
            target = torch.tensor([column[label] for _, _, label in part], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**tokens).logits
            torch.nn.functional.cross_entropy(logits.float(), target).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad(set_to_none=True)
        model.eval()
        if after_epoch:
            after_epoch(checker, epoch)
    return checker, {"examples": len(data), "steps": steps,
                     "seconds": round(time.perf_counter() - began)}


def save_checker(checker: ClaimChecker, name: str) -> Path:
    path = MODELS / f"verify-{name}"
    checker.model.save_pretrained(path)
    checker.tokenizer.save_pretrained(path)
    return path
