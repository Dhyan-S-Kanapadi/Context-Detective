import pytest
from app.averimatec_text_diagnostic import select_cases, load_manifest
from app.verification_eval import evaluate_dataset
from app.scifact_oracle_nli import FeverOracleProvider


def row(label, *answers):
    return {"label": label, "claim_text": "Claim about a photo", "justification": "GOLD LABEL SECRET",
            "metadata": {"transcription": "do not pass this"}, "questions": [
                {"question": f"Question {i}", "answers": [answer]} for i, answer in enumerate(answers)]}


def text_answer(value="annotated text", **kw):
    return {"answer_type": "Extractive", "answer_text": value, "source_url": "https://example.org/a", **kw}


def test_manifest_requires_exact_pinned_bytes(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="pinned revision"):
        load_manifest(path)


def test_text_only_complete_and_partial_and_missing():
    cohorts, meta = select_cases([row("Supported", text_answer()),
        row("Refuted", text_answer(), {"answer_type": "Image", "image_answers": ["private"]}),
        row("Not Enough Evidence", {"answer_type": "Unanswerable", "answer_text": "none"})])
    assert len(cohorts["all_annotated_answers_fit_text"].cases) == 1
    partial = cohorts["partial_annotated_text"].cases[0]
    assert partial.expected == "contradicts" and len(partial.premises) == 1
    assert meta["omitted_answers"] == {"nontext_or_unanswerable": 2}
    assert meta["excluded_cases"] == {"no_fitting_annotated_text": 1}
    assert meta["official_multimodal_label_counts"]["unknown"] == 1


def test_long_answer_not_truncated_or_replaced():
    cohorts, meta = select_cases([row("Refuted", text_answer(), text_answer("x" * 601))])
    assert len(cohorts["partial_annotated_text"].cases[0].premises) == 1
    assert meta["omitted_answers"] == {"over_excerpt_budget": 1}


def test_boolean_explanation_and_source_required():
    answer = {"answer_type": "Boolean", "answer_text": "Yes", "boolean_explanation": "Annotated explanation", "source_url": "https://example.org/b"}
    cohorts, meta = select_cases([row("Conflicting Evidence/Cherrypicking", answer,
                                    {**answer, "source_url": "file:///not-a-source"})])
    premise=cohorts["partial_annotated_text"].cases[0].premises[0]
    assert premise.text == "Question: Question 0\nAnswer: Yes\nExplanation: Annotated explanation"
    assert meta["omitted_answers"] == {"missing_text_or_source": 1}


def test_existing_grounding_pipeline_never_receives_gold_metadata(monkeypatch):
    cohorts, _ = select_cases([row("Supported", text_answer())])
    provider = object.__new__(FeverOracleProvider)
    calls=[]
    def classify(premise, hypothesis, deadline):
        calls.append((premise,hypothesis))
        return "entailment", 1.0
    monkeypatch.setattr(provider, "score", classify)
    result = evaluate_dataset(cohorts["all_annotated_answers_fit_text"], "validation", provider)
    assert result["correct"] == 1
    assert calls == [("Question: Question 0\nAnswer: annotated text", "Claim about a photo")]
