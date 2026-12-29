import json

from app.verification_benchmark import sample_records
from app.verification_calibration import choose_policy, metrics, score_split
from app.verification_eval import validate_dataset
from test_verification_benchmark import source_rows


def test_exclude_prior_ids_pages_and_normalized_text():
    old, _ = sample_records(source_rows(), 1)
    prior = validate_dataset(json.dumps(old).encode())
    rows = source_rows()
    rows.extend([
        {"unique_id": "same-page", "revision_type": "real", "label": "SUPPORTS",
         "claim": "novel a", "evidence": "novel b", "page": prior.cases[0].group_id.upper()},
        {"unique_id": "same-text", "revision_type": "real", "label": "REFUTES",
         "claim": prior.cases[0].premises[0].text.upper(), "evidence": "novel c", "page": "novel d"},
    ])
    new, _ = sample_records(rows, 4, seed="different", split="validation", exclude=prior.cases)
    ids = {case["case_id"] for case in new["cases"]}
    assert not ids & {case.case_id for case in prior.cases}
    assert not ids & {"same-page", "same-text"}


def test_strict_floor_includes_unknown_overclaims_and_ties():
    rows = [("supports", "supports", 3), ("contradicts", "contradicts", 2),
            ("unknown", "supports", 2), ("unknown", "unknown", 4),
            ("contradicts", "supports", 1), ("supports", "failure", None)]
    assert choose_policy(rows) == 2
    result = metrics(rows, 2)
    assert result["non_unknown"] == 1
    assert result["incorrect_non_unknown"] == result["unknown_overclaims"] == 0
    assert result["failures"] == 1
    assert metrics(rows, 2, baseline=True)["incorrect_non_unknown"] == 2


def test_no_validation_coverage_is_explicit():
    rows = [("supports", "supports", 1), ("unknown", "contradicts", 2)]
    assert choose_policy(rows) is None
    assert metrics(rows, None)["conditional_accuracy"] is None


def test_inference_only_gets_text_and_requested_split():
    validation, _ = sample_records(source_rows(), 1, split="validation")
    dataset = validate_dataset(json.dumps(validation).encode())
    calls = []
    class Provider:
        budget_seconds = 1
        def score(self, premise, claim, deadline):
            calls.append((premise, claim))
            return "neutral", 1.0
    rows, _ = score_split(dataset, "validation", Provider())
    assert calls == [(case.premises[0].text, case.claim) for case in dataset.cases]
    assert all(pred == "unknown" for _, pred, _ in rows)
