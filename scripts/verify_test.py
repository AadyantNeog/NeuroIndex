"""The one final test of the claim checker. Refuses to run again once results exist.

SciFact's own test labels are private, so this is its public dev file: 300 claims that nothing here
was trained or tuned on. Many of their abstracts do occur in training with other claims, so pairs
whose abstract was never seen are also scored separately.
"""

from __future__ import annotations

import sys

import yaml

from neuroindex.evaluation.record import ROOT, save
from neuroindex.verify.checker import BASE_MODEL, ClaimChecker, decide
from neuroindex.verify.claims import LABELS, load_pairs, seen_documents
from neuroindex.verify.scoring import bootstrap, confusion, label_scores

RESULT = ROOT / "results" / "verify_test.json"


def main() -> None:
    if RESULT.exists():
        sys.exit(f"{RESULT.name} exists. The test claims are read once, so this will not run again.")
    config = yaml.safe_load((ROOT / "configs" / "stage4_scifact.yaml").read_text())
    pairs, seen = load_pairs("test", final=True), seen_documents()
    inputs = ([p.claim for p in pairs], [p.title for p in pairs], [p.sentences for p in pairs])
    systems = {}
    for name, path, window in (("untuned", BASE_MODEL, None), ("untuned_1_sentence", BASE_MODEL, 1),
                               ("final", ROOT / "data" / "models" / config["model"], None)):
        systems[name] = decide(ClaimChecker(path, window).check(*inputs))
    groups = {"all": range(len(pairs)),
              "unseen_abstracts": [i for i, p in enumerate(pairs) if p.doc_id not in seen],
              "seen_abstracts": [i for i, p in enumerate(pairs) if p.doc_id in seen]}
    results = {}
    for group, rows in groups.items():
        truth = [pairs[i].label for i in rows]
        chosen = {name: [labels[i] for i in rows] for name, labels in systems.items()}
        ranges = bootstrap([pairs[i].claim_id for i in rows], truth, chosen)
        results[group] = {"pairs": len(truth), "systems": {
            name: {**label_scores(truth, labels), "intervals": ranges[name],
                   "confusion": confusion(truth, labels)} for name, labels in chosen.items()}}
    save("verify_test", config, results)
    for group, result in results.items():
        print(f"\n### {group}: {result['pairs']} pairs")
        for name, r in result["systems"].items():
            print(f"{name:19} macro F1 {r['macro_f1']:.3f}  accuracy {r['accuracy']:.3f}  "
                  f"{r['intervals']}")
            if name == "final":
                for label in LABELS:
                    print(f"   {label:13}", r[label], "| predicted as", r["confusion"][label])


if __name__ == "__main__":
    main()
