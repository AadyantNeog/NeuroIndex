"""Fine-tune the cross-encoder on groups of one right paper and several hard negatives.

The loss asks the model to score the right paper above the wrong ones in the same group (softmax
cross-entropy). That matches the job, which is ordering, better than asking for a yes or no on
each paper alone. With a teacher, the target is the teacher's spread of preference over the group
instead of all the weight on one paper.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from neuroindex.rerank.cross_encoder import CrossEncoder

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "data" / "models"


# People often wrap the topic in a request. Dev-set errors showed the model matching the wrapper
# ("research papers", "recommend") instead of the topic, so some training queries get one too.
# The same wrapper is scored against every paper in the group, so it carries no signal.
WRAPPERS = {
    "topic": ("papers about {}", "Are there any papers on {}?", "Can you recommend a study on {}?",
              "I am looking for research about {}", "Which works deal with {}?",
              "Has anyone published research on {}?", "Point me to articles covering {}",
              "What is some recent literature on {}?"),
    "question": ("Is there a paper that answers this: {}", "{} Any studies on this?",
                 "I need references for the following question. {}",
                 "Which publications look at this? {}"),
}


def wrap(query: str, source: str, rng: random.Random) -> str:
    kind = "question" if source == "arxiv-question" else "topic"
    text = query if kind == "question" else query.rstrip(".?! ")
    return rng.choice(WRAPPERS[kind]).format(text)


@dataclass(frozen=True)
class Settings:
    name: str
    sources: tuple[str, ...] = ("arxiv", "scifact")
    learning_rate: float = 2e-5
    epochs: int = 1
    negatives: int = 7
    groups_per_step: int = 8
    max_tokens: int = 320  # covers almost every query plus abstract; 512 would be much slower
    warmup: float = 0.1
    wrap_share: float = 0.0  # share of arXiv queries phrased as a request
    seed: int = 13
    teacher: bool = False  # learn from teacher scores (see distill.py) instead of 1 right, 7 wrong
    temperature: float = 1.0  # higher spreads the teacher's preference over more papers


def load_groups(sources: tuple[str, ...]) -> list[dict]:
    path = ROOT / "data" / "rerank" / "groups.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["source"].split("-")[0] in sources]


def make_group(group: dict, negatives: int, rng: random.Random,
               wrap_share: float = 0.0) -> tuple[str, list[str]] | None:
    """The right paper goes first. Negatives are redrawn every epoch for variety."""
    if len(group["negatives"]) < negatives:
        return None
    query = group["query"]
    if wrap_share and group["source"].startswith("arxiv") and rng.random() < wrap_share:
        query = wrap(query, group["source"], rng)
    return query, [rng.choice(group["positives"]),
                   *rng.sample(group["negatives"], negatives)]


def load_teacher_groups(sources: tuple[str, ...]) -> list[dict]:
    from neuroindex.rerank.distill import LISTS, texts_for

    rows = [json.loads(line) for line in LISTS.read_text(encoding="utf-8").splitlines()]
    cache: dict[str, list[str]] = {}
    return [{"source": r["source"], "query": r["query"], "scores": r["scores"],
             "texts": [texts_for(r["source"], cache)[d] for d in r["docs"]]}
            for r in rows if r["source"].split("-")[0] in sources]


def make_teacher_group(group: dict, size: int, rng: random.Random,
                       wrap_share: float = 0.0) -> tuple[str, list[str], list[float]]:
    """A random handful of the scored papers, so each epoch compares different ones."""
    picked = rng.sample(range(len(group["texts"])), size)
    query = group["query"]
    if wrap_share and group["source"].startswith("arxiv") and rng.random() < wrap_share:
        query = wrap(query, group["source"], rng)
    return query, [group["texts"][i] for i in picked], [group["scores"][i] for i in picked]


def train(settings: Settings) -> tuple[Path, dict]:
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    rng = random.Random(settings.seed)
    encoder = CrossEncoder()
    model, tokenizer = encoder.model.float().train(), encoder.tokenizer
    width = settings.negatives + 1
    if settings.teacher:
        groups = [g for g in load_teacher_groups(settings.sources) if len(g["texts"]) >= width]
    else:
        groups = [g for g in load_groups(settings.sources)
                  if len(g["negatives"]) >= settings.negatives]
    steps = settings.epochs * (len(groups) // settings.groups_per_step)
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=0.01)
    warm = max(1, int(steps * settings.warmup))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    step, losses, began = 0, [], time.perf_counter()
    for _ in range(settings.epochs):
        rng.shuffle(groups)
        for start in range(0, len(groups) - settings.groups_per_step + 1, settings.groups_per_step):
            chosen = groups[start:start + settings.groups_per_step]
            if settings.teacher:
                full = [make_teacher_group(g, width, rng, settings.wrap_share) for g in chosen]
                made = [(query, texts) for query, texts, _ in full]
                target = torch.softmax(torch.tensor([t for _, _, t in full], device="cuda")
                                       / settings.temperature, dim=1)
            else:
                made = [make_group(g, settings.negatives, rng, settings.wrap_share) for g in chosen]
                target = torch.zeros(len(made), dtype=torch.long, device="cuda")
            batch = tokenizer([q for q, texts in made for _ in texts],
                              [t for _, texts in made for t in texts], padding=True,
                              truncation="only_second", max_length=settings.max_tokens,
                              return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model(**batch).logits.view(-1, width)
            loss = torch.nn.functional.cross_entropy(scores.float(), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad(set_to_none=True)
            losses.append(loss.item())
            step += 1
            if step % 200 == 0:
                print(f"{settings.name} {step}/{steps} loss {np.mean(losses[-200:]):.3f}",
                      flush=True)
    path = MODELS / settings.name
    model.eval().save_pretrained(path)
    tokenizer.save_pretrained(path)
    stats = {"settings": asdict(settings), "groups": len(groups), "steps": step,
             "loss_first_100": round(float(np.mean(losses[:100])), 3),
             "loss_last_100": round(float(np.mean(losses[-100:])), 3),
             "seconds": round(time.perf_counter() - began)}
    return path, stats
