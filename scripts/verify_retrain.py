"""Retrain the claim checker with computer science sentences, and compare on dev data.

  python scripts/verify_retrain.py baseline            # the SciFact-only checker, for comparison
  python scripts/verify_retrain.py train SEED [SEED]   # new checker; the first seed's model is kept

Two dev sets: SciFact dev claims, and synthetic sentences about papers held out of training.
"Flagged" means not judged supported, which is what a reader sees.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from neuroindex.evaluation.record import ROOT, save
from neuroindex.verify.checker import ClaimChecker, decide
from neuroindex.verify.claims import SUPPORTED, load_pairs
from neuroindex.verify.scoring import label_scores
from neuroindex.verify.train import (
    Settings,
    save_checker,
    synthetic_examples,
    synthetic_rows,
    train,
)

SETTINGS = Settings("cs", computer_science=True, scifact_copies=2, epochs=2, batch=16,
                    learning_rate=3e-5)


def evaluate(checker: ClaimChecker) -> dict:
    pairs = load_pairs("dev")
    labels = decide(checker.check([p.claim for p in pairs], [p.title for p in pairs],
                                  [p.sentences for p in pairs]))
    scifact = label_scores([p.label for p in pairs], labels)
    rows = synthetic_examples(synthetic_rows("dev"), seed=13)
    probabilities = checker.check([claim for _, claim, _, _ in rows], [""] * len(rows),
                                  [(premise,) for premise, _, _, _ in rows])
    flagged = np.array([label != SUPPORTED for label in decide(probabilities)])
    kinds = np.array([kind.split("_")[0] for _, _, _, kind in rows])
    return {"scifact_dev_macro_f1": scifact["macro_f1"],
            "flagged_by_kind": {kind: f"{int(flagged[kinds == kind].sum())}/"
                                      f"{int((kinds == kind).sum())}"
                                f" = {flagged[kinds == kind].mean():.3f}"
                                for kind in ("faithful", "stated", "extended", "swapped",
                                             "unrelated")}}


def main() -> None:
    if sys.argv[1] == "baseline":
        results = {"scifact_only": evaluate(ClaimChecker(ROOT / "data/models/verify-plain"))}
        print(json.dumps(results, indent=1))
        save("verify_retrain_baseline_dev", {}, results)
        return
    from dataclasses import asdict, replace

    results = {}
    for number, seed in enumerate(map(int, sys.argv[2:])):
        checker, stats = train(replace(SETTINGS, seed=seed),
                               lambda c, e: print(f"epoch {e}", evaluate(c), flush=True))
        results[seed] = {**evaluate(checker), "training": stats}
        if number == 0:
            print(Path(save_checker(checker, SETTINGS.name)).name)
        del checker
        torch.cuda.empty_cache()
    save("verify_retrain_dev", asdict(SETTINGS), results)


if __name__ == "__main__":
    main()
