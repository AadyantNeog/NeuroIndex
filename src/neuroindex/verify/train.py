"""Fine-tune the claim checker on SciFact training claims."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from neuroindex.verify.checker import MAX_TOKENS, ClaimChecker, windows
from neuroindex.verify.claims import LABELS, NOT_ENOUGH, Pair, load_pairs

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "data" / "models"


@dataclass(frozen=True)
class Settings:
    name: str
    evidence_only: bool = False  # also train on just the sentences annotators marked
    evidence_removed: bool = False  # and on the abstract without them, as NOT_ENOUGH
    other_abstracts: float = 0.0  # share of claims also paired with an unrelated abstract
    epochs: int = 4
    learning_rate: float = 2e-5
    batch: int = 8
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


def train(settings: Settings, after_epoch=None) -> tuple[ClaimChecker, dict]:
    """Fine-tune and return the checker. after_epoch(checker, epoch) is called for monitoring."""
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    rng, checker = random.Random(settings.seed), ClaimChecker()
    model, data = checker.model, examples(load_pairs("train"), settings)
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
