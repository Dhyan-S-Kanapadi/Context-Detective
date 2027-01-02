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


def test_fever_oracle_adapter_preserves_conflict_and_shared_deadline(monkeypatch):
    from app.scifact_oracle_nli import FeverOracleProvider
    from app.verification_eval import evaluate_dataset
    corpus = [{"doc_id": 1, "abstract": ["supports"]}, {"doc_id": 2, "abstract": ["contradicts"]}]
    rows = [{"id": 1, "claim": "claim", "evidence": {
        "1": [{"label": "SUPPORT", "sentences": [0]}],
        "2": [{"label": "CONTRADICT", "sentences": [0]}]}}]
    dataset, _ = oracle_cases(corpus, rows)
    calls = []
    provider = object.__new__(FeverOracleProvider)
    def score(premise, claim, deadline):
        calls.append((premise, claim, deadline))
        return ("entailment" if premise == "supports" else "contradiction", 2.0)
    monkeypatch.setattr(provider, "score", score)
    result = evaluate_dataset(dataset, "validation", provider)
    assert result["correct"] == 1
    assert result["confusion"]["conflicting"]["conflicting"] == 1
    assert calls[0][:2] == ("supports", "claim") and calls[1][:2] == ("contradicts", "claim")
    assert calls[0][2] == calls[1][2]
    assert result["provider"]["pipeline_version"] == "fever-oracle-eval-v1"


@pytest.mark.parametrize("score,expected", [(None, "unknown"), (("neutral", 0.0), "unknown"),
                                           (("contradiction", 4.0), "contradicts")])
def test_fever_oracle_adapter_does_not_invent_missing_evidence(monkeypatch, score, expected):
    from app.scifact_oracle_nli import FeverOracleProvider
    from app.verification_eval import evaluate_dataset
    corpus = [{"doc_id": 1, "abstract": ["evidence"]}]
    rows = [{"id": 1, "claim": "claim", "evidence": {"1": [{"label": "SUPPORT", "sentences": [0]}]}}]
    dataset, _ = oracle_cases(corpus, rows)
    provider = object.__new__(FeverOracleProvider)
    monkeypatch.setattr(provider, "score", lambda *args: score)
    result = evaluate_dataset(dataset, "validation", provider)
    assert result["confusion"]["supports"][expected] == 1
    assert result["correct"] == 0


def test_insufficient_selects_cited_complete_sentences_without_model_predictions():
    from app.scifact_oracle_nli import insufficient_cases
    corpus = [{"doc_id": 1, "abstract": ["gold unrelated", "Claim concerning study", "claim concerning trial",
                                         "claim " * 101]},
              {"doc_id": 2, "abstract": ["Claim concerning study"]},
              {"doc_id": 3, "abstract": ["claim concerning research"]}]
    claims = [{"id": 1, "claim": "Claim concerning disease", "evidence": {}, "cited_doc_ids": [2, 1, 1]},
              {"id": 2, "claim": "annotated", "evidence": {"3": []}, "cited_doc_ids": [3]}]
    dataset, skipped = insufficient_cases(corpus, claims)
    assert dataset.cases[0].expected == "unknown"
    assert [(p.source_id, p.text) for p in dataset.cases[0].premises] == [("1", "Claim concerning study")]
    assert skipped == {"has_annotated_rationale": 1}


def test_insufficient_refuses_missing_cited_document():
    from app.scifact_oracle_nli import insufficient_cases
    with pytest.raises(ValueError, match="missing"):
        insufficient_cases([], [{"id": 1, "claim": "claim", "evidence": {}, "cited_doc_ids": [99]}])


def test_insufficient_excludes_cases_without_complete_fitting_sentence():
    from app.scifact_oracle_nli import insufficient_cases
    corpus = [{"doc_id": 1, "abstract": ["a" * 601]}, {"doc_id": 2, "abstract": ["fits"]}]
    rows = [{"id": 1, "claim": "claim", "evidence": {}, "cited_doc_ids": [1, 2]},
            {"id": 2, "claim": "claim two", "evidence": {}, "cited_doc_ids": [2]},
            {"id": 3, "claim": "claim three", "evidence": {}, "cited_doc_ids": []}]
    dataset, skipped = insufficient_cases(corpus, rows)
    assert [c.case_id for c in dataset.cases] == ["2"]
    assert skipped == {"no_fitting_sentence": 1, "no_cited_document": 1}


def test_insufficient_real_aggregator_counts_false_non_unknown(monkeypatch):
    from app.scifact_oracle_nli import insufficient_cases, FeverOracleProvider
    from app.verification_eval import evaluate_dataset
    dataset, _ = insufficient_cases([{"doc_id": 1, "abstract": ["unrelated"]}],
                                    [{"id": 1, "claim": "claim", "evidence": {}, "cited_doc_ids": [1]}])
    provider = object.__new__(FeverOracleProvider)
    monkeypatch.setattr(provider, "score", lambda *args: ("entailment", 2.0))
    result = evaluate_dataset(dataset, "validation", provider)
    assert result["non_unknown_on_unknown_expected"] == 1
    assert result["confusion"]["unknown"]["supports"] == 1
    assert result["correct"] == 0
