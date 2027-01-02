import pytest
from app.scifact_oracle_nli import oracle_cases


def test_oracle_uses_complete_annotated_rationale_and_excludes_unlabeled():
    corpus = [{"doc_id": 1, "abstract": ["irrelevant", "gold one", "gold two"]}]
    rows = [{"id": 1, "claim": "claim", "evidence": {"1": [{"label": "SUPPORT", "sentences": [2, 1]}]}},
            {"id": 2, "claim": "unknown", "evidence": {}}]
    cases, skipped = oracle_cases(corpus, rows)
    assert cases.cases[0].premises[0].text == "gold one gold two"
    assert cases.cases[0].expected == "supports"
    assert cases.cases[0].split == "validation"
    assert skipped == {"no_annotated_rationale": 1}


def test_oracle_keeps_opposing_sources_and_skips_overlong_complete_rationales():
    corpus = [{"doc_id": 1, "abstract": ["supports", "a" * 601]}, {"doc_id": 2, "abstract": ["contradicts"]}]
    rows = [{"id": 1, "claim": "claim", "evidence": {"1": [{"label": "SUPPORT", "sentences": [0]}],
                                                      "2": [{"label": "CONTRADICT", "sentences": [0]}]}},
            {"id": 2, "claim": "different", "evidence": {"1": [{"label": "SUPPORT", "sentences": [1]}]}}]
    cases, skipped = oracle_cases(corpus, rows)
    assert cases.cases[0].expected == "conflicting"
    assert len(cases.cases[0].premises) == 2
    assert skipped == {"rationale_over_excerpt_budget": 1}


def test_oracle_rejects_invalid_rationale_index():
    with pytest.raises(ValueError, match="reference"):
        oracle_cases([{"doc_id": 1, "abstract": ["gold"]}],
                     [{"id": 1, "claim": "claim", "evidence": {"1": [{"label": "SUPPORT", "sentences": [-1]}]}}])
