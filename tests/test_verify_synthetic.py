import random

from neuroindex.verify.synthetic import edited_words, stated_version, usable_kinds

ABSTRACT = "TreeFix is a dependency parser trained on news text. It runs faster than older parsers."
GOOD = {
    "faithful_1": "TreeFix is a dependency parser that runs faster than older parsers.",
    "extended_1": "TreeFix is a dependency parser that runs faster than older parsers on long sentences.",
    "faithful_2": "The dependency parser TreeFix is trained on news text.",
    "swapped_2": "The dependency parser TreeFix is trained on legal text.",
    "faithful_3": "TreeFix runs faster than older dependency parsers do.",
}


def test_small_real_edits_are_kept():
    assert set(usable_kinds(GOOD, ABSTRACT)) == set(GOOD)
    assert edited_words(GOOD["faithful_2"], GOOD["swapped_2"]) == (["news"], ["legal"])


def test_rewrites_and_non_edits_are_dropped():
    rewrite = "Parsing long legal documents becomes simple once enough servers are available to everyone."
    kept = usable_kinds({**GOOD, "extended_1": rewrite, "swapped_2": GOOD["faithful_2"]}, ABSTRACT)
    assert set(kept) == {"faithful_1", "faithful_2", "faithful_3"}


def test_an_added_phrase_found_in_the_abstract_is_not_overreach():
    copy = "TreeFix is a dependency parser trained on news text that runs faster than older parsers."
    assert "extended_1" not in usable_kinds({**GOOD, "extended_1": copy}, ABSTRACT)


def test_stated_version_adds_only_the_detail():
    made = stated_version(ABSTRACT, GOOD["extended_1"], random.Random(0))
    assert GOOD["extended_1"] in made
    assert made.replace(GOOD["extended_1"], "").split() == ABSTRACT.split()
