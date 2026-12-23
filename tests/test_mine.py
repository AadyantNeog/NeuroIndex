import random

import numpy as np

from neuroindex.rerank.cross_encoder import blend, rerank
from neuroindex.rerank.mine import pick_negatives
from neuroindex.rerank.train import make_group


def test_negatives_skip_answers_held_out_padding_top_ranks_and_near_duplicates():
    vectors = np.eye(8, dtype=np.float32)
    vectors[5] = vectors[0]  # paper 5 means the same as the answer, paper 0
    ranked = np.array([6, 0, 1, 5, 2, 3, -1])
    assert pick_negatives(ranked, {0}, {2}, vectors, skip_top=1) == [1, 3]


def test_the_right_paper_is_first_and_never_a_negative():
    group = {"query": "q", "positives": ["yes"], "negatives": [f"n{i}" for i in range(9)]}
    query, texts = make_group(group, 7, random.Random(0))
    assert query == "q" and texts[0] == "yes" and len(set(texts)) == 8 and "yes" not in texts[1:]
    assert make_group(group, 10, random.Random(0)) is None


def test_rerank_only_moves_the_head():
    candidates = np.array([[10, 11, 12, 13], [20, 21, -1, -1]])
    scores = np.array([[1.0, 3.0, 2.0, 99.0], [1.0, 2.0, -np.inf, -np.inf]])
    assert rerank(candidates, scores, 3).tolist() == [[11, 12, 10, 13], [21, 20, -1, -1]]


def test_blend_sits_between_search_order_and_reranker_order():
    candidates = np.array([[10, 11, 12]])
    scores = np.array([[0.0, 1.0, 5.0]])  # the reranker wants 12, 11, 10
    assert blend(candidates, scores, 3, None).tolist() == [[12, 11, 10]]
    assert blend(candidates, scores, 3, 0.01).tolist() == [[10, 11, 12]]
    assert blend(candidates, scores, 3, 100.0).tolist() == [[12, 11, 10]]


def test_wrapping_keeps_the_topic_and_leaves_scifact_alone():
    group = {"source": "arxiv-keywords", "query": "sparse attention", "positives": ["yes"],
             "negatives": ["a", "b"]}
    query, _ = make_group(group, 2, random.Random(0), wrap_share=1.0)
    assert "sparse attention" in query and query != "sparse attention"
    group["source"] = "scifact"
    assert make_group(group, 2, random.Random(0), wrap_share=1.0)[0] == "sparse attention"
