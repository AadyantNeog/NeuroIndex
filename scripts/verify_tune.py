"""Fine-tune claim checker variants, three seeds each, and compare them on dev.

  python scripts/verify_tune.py NAME [NAME ...]
  python scripts/verify_tune.py choose

Results are averaged over seeds because the data is small: one lucky seed can look like progress.
The first seed's model is the one kept, whatever its score, so no seed is hand-picked.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace

import numpy as np
import torch
import yaml

from neuroindex.evaluation.record import ROOT, save
from neuroindex.verify.checker import decide
from neuroindex.verify.claims import LABELS, load_pairs
from neuroindex.verify.scoring import label_scores
from neuroindex.verify.train import Settings, save_checker, train

SEEDS = (13, 14, 15)
VARIANTS = {s.name: s for s in (
    Settings("plain", epochs=6),
    Settings("evidence", evidence_only=True),
    Settings("evidence-hard", evidence_only=True, evidence_removed=True, other_abstracts=0.3),
)}


def run(settings: Settings) -> None:
    pairs = load_pairs("dev")
    truth = [p.label for p in pairs]
    inputs = ([p.claim for p in pairs], [p.title for p in pairs], [p.sentences for p in pairs])
    finals, curves, stats = [], [], {}
    for seed in SEEDS:
        curve = []

        def score(checker, epoch, curve=curve):
            curve.append(label_scores(truth, decide(checker.check(*inputs))))

        checker, stats = train(replace(settings, seed=seed), score)
        if seed == SEEDS[0]:
            save_checker(checker, settings.name)
        finals.append(curve[-1])
        curves.append([c["macro_f1"] for c in curve])
        del checker
        torch.cuda.empty_cache()
        print(f"{settings.name} seed {seed}: macro F1 by epoch {curves[-1]} {stats}", flush=True)
    average = {label: {k: round(float(np.mean([f[label][k] for f in finals])), 4)
                       for k in ("precision", "recall", "f1")} for label in LABELS}
    macro = [f["macro_f1"] for f in finals]
    results = {"macro_f1_mean": round(float(np.mean(macro)), 4), "macro_f1_each_seed": macro,
               "labels": average, "macro_f1_by_epoch": curves, "training": stats}
    save(f"verify_dev_{settings.name}", {**asdict(settings), "seeds": SEEDS}, results)
    print(f"== {settings.name}: mean macro F1 {results['macro_f1_mean']} {macro}")
    for label in LABELS:
        print(f"   {label:13}", average[label], flush=True)


def choose() -> None:
    found = {name: json.loads((ROOT / "results" / f"verify_dev_{name}.json").read_text())["results"]
             for name in VARIANTS}
    best = max(found, key=lambda name: found[name]["macro_f1_mean"])
    (ROOT / "configs" / "stage4_scifact.yaml").write_text(
        "# Chosen on dev claims by scripts/verify_tune.py choose. Do not edit by hand.\n"
        + yaml.safe_dump({"model": f"verify-{best}"}))
    print({name: r["macro_f1_mean"] for name, r in found.items()}, "->", best)


if __name__ == "__main__":
    if sys.argv[1:] == ["choose"]:
        choose()
    else:
        for variant in sys.argv[1:]:
            run(VARIANTS[variant])
