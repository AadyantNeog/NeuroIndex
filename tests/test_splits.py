"""Leak checks on the frozen splits. These need the downloaded benchmarks."""

import itertools
import json

import pytest

from neuroindex.evaluation import datasets as ds

pytestmark = pytest.mark.skipif(not (ds.RAW / "scifact").exists(), reason="data not downloaded")


@pytest.mark.parametrize("name", ds.NAMES)
def test_no_query_id_or_text_in_two_splits(name):
    queries, _, _ = ds._load_all(name)
    for (_, a), (_, b) in itertools.combinations(ds.load_splits()[name].items(), 2):
        assert not set(a) & set(b)
        assert not {queries[q].strip().lower() for q in a} & {
            queries[q].strip().lower() for q in b}


def test_litsearch_dev_and_test_share_no_relevant_paper():
    splits = ds.load_splits()["litsearch"]
    _, qrels, _ = ds._load_all("litsearch")
    papers = {s: {d for q in ids for d in qrels[q]} for s, ids in splits.items()}
    assert not papers["dev"] & papers["test"]


@pytest.mark.parametrize("name", ds.NAMES)
def test_frozen_splits_match_the_generator(name):
    assert ds.load_splits()[name] == ds.make_splits()[name]


def test_test_split_needs_an_explicit_flag():
    with pytest.raises(PermissionError):
        ds.load_queries("scifact", "test")


@pytest.mark.parametrize("name", ["scifact", "nfcorpus"])
def test_every_judged_document_is_in_the_corpus(name):
    known = set(ds.load_corpus(name).doc_ids)
    _, qrels, _ = ds._load_all(name)
    assert not {d for docs in qrels.values() for d in docs} - known


def test_official_test_sets_are_unchanged():
    for name in ("scifact", "nfcorpus"):
        assert ds.load_splits()[name]["test"] == ds._load_all(name)[2]["test"]


@pytest.mark.skipif(not (ds.RAW / "scifact-claims").exists(), reason="claims not downloaded")
def test_beir_scifact_test_is_scifact_dev():
    """Documents why stage 4 must never tune on SciFact dev."""
    queries, _, official = ds._load_all("scifact")
    lines = (ds.RAW / "scifact-claims" / "claims_dev.jsonl").read_text(encoding="utf-8")
    dev = {str(row["id"]): row["claim"] for row in map(json.loads, lines.splitlines())}
    assert {q: queries[q] for q in official["test"]} == dev
