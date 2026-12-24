import random

import numpy as np
import pytest

from neuroindex.verify import claims
from neuroindex.verify.checker import combine, windows
from neuroindex.verify.scoring import bootstrap, confusion, label_scores
from neuroindex.verify.train import Settings, examples, grouped_by_length

S, C, N = claims.LABELS
needs_data = pytest.mark.skipif(not claims.FOLDER.exists(), reason="claims not downloaded")


def test_scores_match_hand_calculation():
    out = label_scores([S, S, C, N], [S, C, C, N])
    assert out[S] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "count": 2}
    assert out[C]["precision"] == 0.5 and out[C]["recall"] == 1.0
    assert out["accuracy"] == 0.75
    assert out["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3, abs=1e-4)
    assert confusion([S, S], [S, C])[S] == {S: 1, C: 1, N: 0}


def test_a_label_never_given_scores_zero():
    assert label_scores([S, C], [S, S])[C]["f1"] == 0.0


def test_bootstrap_interval_contains_the_estimate_and_finds_a_clear_gap():
    rng = np.random.default_rng(0)
    truth = [claims.LABELS[i] for i in rng.integers(0, 3, 300)]
    noisy = [t if rng.random() < 0.5 else S for t in truth]
    out = bootstrap([str(i // 2) for i in range(300)], truth, {"noisy": noisy, "perfect": truth},
                    n=300)
    low, high = out["noisy"]["macro_f1"]
    assert low < label_scores(truth, noisy)["macro_f1"] < high
    assert out["perfect"]["macro_f1_minus_noisy"][0] > 0


def test_windows_and_combining():
    assert windows("T", ["a", "b"], None) == ["T a b"]
    assert windows("T", ["a", "b", "c"], 2) == ["a b", "b c"]
    assert windows("T", ["a"], 3) == ["T a"]
    merged = combine(np.array([[0.05, 0.05, 0.9], [0.9, 0.02, 0.08]]))
    assert merged.argmax() == 0 and merged.sum() == pytest.approx(1)


@needs_data
def test_splits_share_no_claim_and_train_dev_share_no_abstract():
    train, dev = claims.load_pairs("train"), claims.load_pairs("dev")
    test = claims.load_pairs("test", final=True)
    assert not {p.claim.lower() for p in train + dev} & {p.claim.lower() for p in test}
    assert not {p.claim_id for p in train} & {p.claim_id for p in dev}
    assert not {p.doc_id for p in train} & {p.doc_id for p in dev}


@needs_data
def test_labels_agree_with_evidence_and_test_is_guarded():
    for pair in claims.load_pairs("train"):
        assert bool(pair.evidence) == (pair.label != N)
        assert all(0 <= i < len(pair.sentences) for i in pair.evidence)
    with pytest.raises(PermissionError):
        claims.load_pairs("test")


def test_extra_training_examples_are_labelled_correctly():
    pairs = [claims.Pair("1", "c1", 10, "T1", ("a", "b", "c", "proof"), S, (3,)),
             claims.Pair("2", "c2", 20, "T2", ("d", "e"), N, ())]
    made = examples(pairs, Settings("x", evidence_only=True, evidence_removed=True,
                                    other_abstracts=1.0))
    assert ("proof", "c1", S) in made
    assert ("a b c", "c1", N) in made
    assert ("T2 d e", "c1", N) in made and ("T1 a b c proof", "c2", N) in made
    assert len(examples(pairs, Settings("x"))) == 2


def test_grouping_by_length_loses_nothing():
    data = [("x" * n, "claim", S) for n in range(107)]
    out = grouped_by_length(data, 8, random.Random(0))
    assert sorted(out) == sorted(data)
    assert np.mean([np.ptp([len(e[0]) for e in out[i:i + 8]]) for i in range(0, 104, 8)]) < 20
