import pytest
from app.scifact_excerpt_benchmark import choose_window, passage_idf, words


def test_window_is_original_bounded_substring_and_query_sensitive():
    passage = "irrelevant filler text.  Rare evidence supports claim. more filler text."
    idf = passage_idf({"a": passage, "b": "irrelevant filler"})
    w = choose_window(passage, "rare evidence supports claim", idf, 33)
    assert "Rare evidence supports claim." in w.excerpt
    assert w.excerpt == passage[w.start:w.end]
    assert len(w.excerpt) <= 33
    assert w.start > 0
    assert passage[w.start-1].isspace()
    assert w.end == len(passage) or passage[w.end].isspace()


def test_tie_breaks_earliest_and_repeated_terms_do_not_inflate():
    passage = "rare rare rare  alpha beta rare"
    idf = {"rare": 1.0, "alpha": 1.0, "beta": 1.0}
    w = choose_window(passage, "rare alpha beta", idf, 15)
    assert words(w.excerpt) == {"alpha", "beta", "rare"}
    assert choose_window("first second third", "missing", {}, 12).start == 0


def test_complete_short_passage_preserved_and_unicode_casefold():
    p = "  Straße!\n"
    w = choose_window(p, "STRASSE", {"strasse": 2.0})
    assert w.excerpt == p and w.start == 0 and w.end == len(p)


def test_no_partial_oversize_token_and_blank_rejected():
    with pytest.raises(ValueError):
        choose_window("x" * 601, "x", {})
    with pytest.raises(ValueError):
        choose_window(" ", "x", {})
    assert choose_window("x" * 601 + " real token", "real", {"real": 1.0}).excerpt == "real token"


def test_idf_uses_presence_not_repeated_counts():
    idf = passage_idf({1: "rare common common common", 2: "common"})
    assert idf["rare"] > idf["common"]


def test_sliding_window_matches_brute_force():
    import math
    import random
    import re

    rng = random.Random(7)
    for _ in range(80):
        passage = " ".join(rng.choices(["a", "bb", "cc", "ddd", "verylongtoken"], k=16))
        limit = rng.randrange(4, 17)
        idf = {"a": 1.2, "bb": 1.4, "cc": 0.7, "ddd": 2.1}
        spans = list(re.finditer(r"\S+", passage))
        candidates = []
        for i, first in enumerate(spans):
            ends = [last.end() for last in spans[i:] if last.end() - first.start() <= limit]
            if ends:
                end = max(ends)
                score = math.fsum(idf.get(w, 0.0) for w in sorted(words(passage[first.start():end])))
                candidates.append((score, first.start(), end))
        if not candidates:
            with pytest.raises(ValueError):
                choose_window(passage, "a bb cc ddd", idf, limit)
        else:
            _, start, end = max(candidates, key=lambda item: (item[0], -item[1]))
            actual = choose_window(passage, "a bb cc ddd", idf, limit)
            assert (actual.start, actual.end) == (start, end)
