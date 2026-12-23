import numpy as np
import pytest

from neuroindex.evaluation.metrics import latency_summary, paired_bootstrap, per_query
from neuroindex.retrieval.base import to_run
from neuroindex.retrieval.fusion import rrf


def test_rrf_matches_hand_calculation():
    ids, scores = rrf([np.array([[7, 3]]), np.array([[3, 9]])], k_out=3, k=60)
    assert ids.tolist() == [[3, 7, 9]]
    assert scores[0] == pytest.approx([1 / 62 + 1 / 61, 1 / 61, 1 / 62])


def test_rrf_ignores_padding():
    ids, _ = rrf([np.array([[-1, -1]]), np.array([[4, -1]])], k_out=3)
    assert ids.tolist() == [[4, -1, -1]]


def test_rrf_weight_changes_the_winner():
    lists = [np.array([[1]]), np.array([[2]])]
    assert rrf(lists, 1, weights=[1.0, 2.0])[0].tolist() == [[2]]


def test_metrics_match_hand_calculation():
    qrels = {"q1": {"a": 1, "b": 1}, "q2": {"c": 1}}
    run = {"q1": {"x": 3.0, "a": 2.0, "b": 1.0}, "q2": {"x": 1.0}}
    out = per_query(qrels, run)
    assert out["MRR@10"].tolist() == [0.5, 0.0]
    assert out["Recall@10"].tolist() == [1.0, 0.0]
    dcg, ideal = 1 / np.log2(3) + 1 / np.log2(4), 1 + 1 / np.log2(3)
    assert out["nDCG@10"][0] == pytest.approx(dcg / ideal)


def test_query_missing_from_run_scores_zero():
    out = per_query({"q1": {"a": 1}, "q2": {"b": 1}}, {"q1": {"a": 1.0}})
    assert out["nDCG@10"].tolist() == [1.0, 0.0]


def test_bootstrap_detects_real_and_absent_gaps():
    rng = np.random.default_rng(0)
    base = rng.random(300)
    assert paired_bootstrap(base, base + 0.05)["significant"]
    assert not paired_bootstrap(base, base + rng.normal(0, 0.2, 300) * 0)["significant"]


def test_to_run_drops_padding():
    assert to_run(np.array([[1, -1]]), np.array([[2.0, 0.0]]), ["q"], ["a", "b"]) == {
        "q": {"b": 2.0}}


def test_latency_summary():
    out = latency_summary(list(range(1, 101)))
    assert out["p50"] == 50.5 and out["n"] == 100
