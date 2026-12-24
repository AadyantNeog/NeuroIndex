"""Does the checker read the abstract, or guess from the claim? Dev claims only.

Each claim is paired with an unrelated abstract, so the only right answer is NOT_ENOUGH.
"""

from __future__ import annotations

import random
from collections import Counter

import yaml

from neuroindex.evaluation.record import ROOT, save
from neuroindex.verify.checker import BASE_MODEL, ClaimChecker, decide
from neuroindex.verify.claims import LABELS, load_pairs

if __name__ == "__main__":
    config = yaml.safe_load((ROOT / "configs" / "stage4_scifact.yaml").read_text())
    pairs, rng, results = load_pairs("dev"), random.Random(13), {}
    cited = {}
    for p in pairs:
        cited.setdefault(p.claim_id, set()).add(p.doc_id)
    others = [rng.choice([o for o in pairs if o.doc_id not in cited[p.claim_id]]) for p in pairs]
    folder = ROOT / "data" / "models"
    models = {"untuned": BASE_MODEL, "final": folder / config["model"],
              "evidence-hard": folder / "verify-evidence-hard"}
    for name, path in models.items():
        labels = decide(ClaimChecker(path).check([p.claim for p in pairs],
                                                 [o.title for o in others],
                                                 [o.sentences for o in others]))
        count = Counter(labels)
        results[name] = {label: round(count[label] / len(pairs), 4) for label in LABELS}
        print(name, results[name], flush=True)
    save("verify_shortcut_dev", {"pairs": len(pairs)}, results)
