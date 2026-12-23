"""Label a sentence as supported, contradicted or not enough evidence, given an abstract.

Uses natural language inference (NLI): given a premise and a hypothesis, does the first imply the
second, contradict it, or neither? Here the abstract is the premise and the claim the hypothesis.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from neuroindex.verify.claims import CONTRADICTED, LABELS, NOT_ENOUGH, SUPPORTED

ROOT = Path(__file__).resolve().parents[3]
BASE_MODEL = ROOT / "data" / "raw" / "nli-base"
_FROM_NLI = {"entailment": SUPPORTED, "contradiction": CONTRADICTED, "neutral": NOT_ENOUGH}
MAX_TOKENS = 512


def windows(title: str, sentences: Sequence[str], size: int | None) -> list[str]:
    """The whole abstract (size None), or every run of `size` sentences."""
    if size is None or len(sentences) <= size:
        return [" ".join([title, *sentences])]
    return [" ".join(sentences[i:i + size]) for i in range(len(sentences) - size + 1)]


def combine(probabilities: np.ndarray) -> np.ndarray:
    """Merge the windows of one abstract: evidence anywhere counts, silence elsewhere does not."""
    support, contradict = probabilities[:, 0].max(), probabilities[:, 1].max()
    merged = np.array([support, contradict, 1 - max(support, contradict)])
    return merged / merged.sum()


class ClaimChecker:
    def __init__(self, path: Path = BASE_MODEL, window: int | None = None,
                 device: str = "cuda") -> None:
        self.window, self.device = window, device
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32)
        self.model.to(device).eval()
        names = [_FROM_NLI.get(self.model.config.id2label[i].lower(),
                               self.model.config.id2label[i]) for i in range(3)]
        self.columns = [names.index(label) for label in LABELS]  # never assume the label order

    @torch.inference_mode()
    def _probabilities(self, premises: list[str], claims: list[str], batch: int) -> np.ndarray:
        order = np.argsort([len(p) for p in premises], kind="stable")
        out = np.empty((len(premises), 3), dtype=np.float64)
        for start in range(0, len(order), batch):
            rows = order[start:start + batch]
            tokens = self.tokenizer([premises[i] for i in rows], [claims[i] for i in rows],
                                    truncation="only_first", max_length=MAX_TOKENS, padding=True,
                                    return_tensors="pt").to(self.device)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                logits = self.model(**tokens).logits
            out[rows] = torch.softmax(logits.float(), dim=1).cpu().numpy()[:, self.columns]
        return out

    def check(self, claims: list[str], titles: list[str], abstracts: list[Sequence[str]],
              batch: int = 32) -> np.ndarray:
        """Probabilities in LABELS order, one row per (claim, abstract)."""
        parts = [windows(t, a, self.window) for t, a in zip(titles, abstracts)]
        flat = self._probabilities([w for part in parts for w in part],
                                   [c for c, part in zip(claims, parts) for _ in part], batch)
        ends = np.cumsum([len(part) for part in parts])
        return np.array([block[0] if len(block) == 1 else combine(block)
                         for block in np.split(flat, ends[:-1])])


def decide(probabilities: np.ndarray) -> list[str]:
    return [LABELS[i] for i in probabilities.argmax(axis=1)]
