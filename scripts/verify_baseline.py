"""How well does the off-the-shelf NLI model check scientific claims? Dev split only."""

from __future__ import annotations

from collections import Counter

from neuroindex.evaluation.record import save
from neuroindex.verify.checker import ClaimChecker, decide
from neuroindex.verify.claims import LABELS, load_pairs
from neuroindex.verify.scoring import bootstrap, confusion, label_scores

WINDOWS = {"whole abstract": None, "1 sentence": 1, "3 sentences": 3}

if __name__ == "__main__":
    pairs = load_pairs("dev")
    truth = [p.label for p in pairs]
    commonest = Counter(p.label for p in load_pairs("train")).most_common(1)[0][0]
    systems = {"always the commonest label": [commonest] * len(pairs)}
    checker = ClaimChecker()
    for name, window in WINDOWS.items():
        checker.window = window
        systems[name] = decide(checker.check([p.claim for p in pairs], [p.title for p in pairs],
                                             [p.sentences for p in pairs]))
    ranges = bootstrap([p.claim_id for p in pairs], truth, systems)
    results = {name: {**label_scores(truth, predicted), "intervals": ranges[name],
                      "confusion": confusion(truth, predicted)}
               for name, predicted in systems.items()}
    save("verify_baseline_dev", {"model": "nli-deberta-v3-small", "pairs": len(pairs)}, results)
    for name, r in results.items():
        print(f"\n{name}: macro F1 {r['macro_f1']:.3f} {r['intervals']['macro_f1']}, "
              f"accuracy {r['accuracy']:.3f}")
        for label in LABELS:
            print(f"   {label:13}", r[label], "| predicted as", r["confusion"][label])
