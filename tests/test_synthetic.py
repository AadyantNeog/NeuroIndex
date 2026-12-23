from neuroindex.rerank.synthetic import usable


def test_easy_or_broken_queries_are_rejected():
    title = "NODIS: Neural Ordinary Differential Scene Understanding"
    assert usable("finding connections between things in a picture", title)
    assert not usable("how does NODIS work on images", title)
    assert not usable("Neural Ordinary Differential Scene Understanding", title)
    assert not usable("what does this paper say about scenes", title)
    assert not usable("scenes", title)
