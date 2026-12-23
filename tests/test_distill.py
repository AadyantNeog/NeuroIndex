import random

import numpy as np

from neuroindex.rerank.distill import choose_candidates
from neuroindex.rerank.train import make_teacher_group


def test_candidates_include_the_answer_once_and_never_held_out_papers():
    ranked = np.array([5, 1, 2, 3, *range(10, 60), -1])
    picked = choose_candidates(ranked, {2}, {1, 3}, random.Random(0))
    assert picked[0] == 2 and len(picked) == len(set(picked))
    assert not {1, 3, -1} & set(picked)
    assert 5 in picked and len(picked) == 15


def test_teacher_scores_stay_with_their_papers():
    group = {"source": "scifact", "query": "q", "texts": [f"t{i}" for i in range(12)],
             "scores": [float(i) for i in range(12)]}
    _, texts, scores = make_teacher_group(group, 8, random.Random(0))
    assert len(set(texts)) == 8
    assert [int(t[1:]) for t in texts] == [int(s) for s in scores]
