import pytest

from neuroindex.ingest.arxiv import clean_latex, in_scope, is_withdrawn, order_key


@pytest.mark.parametrize("raw, expected", [
    (r"Erd\H{o}s and Poincar\'e", "Erdős and Poincaré"),
    (r'G{\"o}del and Schr\"{o}dinger', "Gödel and Schrödinger"),
    (r"$\alpha$-divergence", "alpha -divergence"),
    (r"\textbf{fast} and \emph{small}", "fast and small"),
    (r"as shown in \cite{foo2020} here", "as shown in here"),
    (r"a 5\% gain", "a 5% gain"),
    ("costs $5 per hour", "costs $5 per hour"),
    ("plain  text\n here", "plain text here"),
])
def test_clean_latex(raw, expected):
    assert clean_latex(raw) == expected


def test_withdrawn_detection():
    assert is_withdrawn("This paper has been withdrawn by the author due to an error.", None)
    assert is_withdrawn("A fine abstract.", "Withdrawn: error in Lemma 2")
    assert not is_withdrawn("We study how products are withdrawn from the market.", "8 pages")


def test_scope_uses_the_primary_category():
    assert in_scope("cs.IR cs.CL") and in_scope("stat.ML cs.LG")
    assert not in_scope("math.AG cs.LG")


def test_order_is_deterministic():
    assert order_key("0704.0001") == order_key("0704.0001") != order_key("0704.0002")
