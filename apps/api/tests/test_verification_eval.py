import json
from copy import deepcopy

import pytest

from app.verification_eval import evaluate_dataset, validate_dataset, MAX_DATASET_BYTES
from app.verification_proposal import VerificationUnavailable


def source_data():
    return {"dataset_id": "synthetic-wiring", "version": "1", "kind": "synthetic_fixture",
            "cases": [
                {"case_id": "one", "group_id": "group-one", "split": "test",
                 "claim": "claim one", "premises": [{"source_id": "one", "text": "premise one"}],
                 "expected": "supports"},
                {"case_id": "two", "group_id": "group-two", "split": "test",
                 "claim": "claim two", "premises": [{"source_id": "two", "text": "premise two"}],
                 "expected": "unknown"},
                {"case_id": "three", "group_id": "group-three", "split": "test",
                 "claim": "claim three", "premises": [{"source_id": "three", "text": "premise three"}],
                 "expected": "contradicts"},
                {"case_id": "four", "group_id": "group-four", "split": "validation",
                 "claim": "claim four", "premises": [{"source_id": "four", "text": "premise four"}],
                 "expected": "supports"},
            ]}


def parse(data):
    return validate_dataset(json.dumps(data).encode())


def proposal(request, status):
    return json.dumps({"checks": [
        {"aspect": "claim", "status": status,
         "citations": [] if status == "unknown" else [{
             "evidence_id": request.evidence[0].evidence_id,
             "quote": request.evidence[0].excerpt,
             "relationship": status,
         }]},
        *[{"aspect": aspect, "status": "unknown", "citations": []}
          for aspect in ("image", "date", "location")],
    ]})


def test_expected_labels_not_given_to_provider_and_failures_count_separately():
    class Provider:
        calls = []
        def propose(self, request):
            assert set(vars(request)) == {"claim", "upload_sha256", "evidence"}
            assert request.claim != "claim four"
            assert request.evidence[0].source_id.startswith("evaluation-source-")
            assert "expected" not in vars(request.evidence[0])
            self.calls.append(request.claim)
            if request.claim == "claim three":
                raise VerificationUnavailable("do not expose private detail")
            return proposal(request, "supports")

    model = Provider()
    result = evaluate_dataset(parse(source_data()), "test", model)
    assert model.calls == ["claim one", "claim two", "claim three"]
    assert result["cases"] == 3 and result["correct"] == 1
    assert result["proposal_coverage"] == pytest.approx(2/3)
    assert result["accuracy_on_non_unknown_proposals"] == .5
    assert result["non_unknown_rate_on_unknown_expected"] == 1
    assert result["failed_assessments"] == 1
    assert result["confusion"]["contradicts"]["provider_unavailable"] == 1
    assert result["scope"] == "text_claim_proposal_not_factual_or_visual_accuracy"
    assert "do not expose" not in str(result)
    assert "claim one" not in str(result)


@pytest.mark.parametrize("leak", ["group", "source", "premise", "claim", "claim_premise_swap"])
def test_no_exact_group_source_or_text_leakage_between_splits(leak):
    data = source_data()
    first, last = data["cases"][0], data["cases"][-1]
    if leak == "group":
        last["group_id"] = first["group_id"]
    elif leak == "source":
        last["premises"][0]["source_id"] = first["premises"][0]["source_id"]
    elif leak == "premise":
        last["premises"][0]["text"] = "  PREMISE    ONE "
    elif leak == "claim":
        last["claim"] = first["claim"]
    else:
        last["premises"][0]["text"] = first["claim"]
    with pytest.raises(ValueError, match="split leakage"):
        parse(data)


@pytest.mark.parametrize("mutation", [
    lambda d: d["cases"][1].update(case_id=d["cases"][0]["case_id"]),
    lambda d: d["cases"][0].update(expected="supported"),
    lambda d: d["cases"][0].update(claim=" "),
    lambda d: d["cases"][0]["premises"].append(deepcopy(d["cases"][0]["premises"][0])),
    lambda d: d["cases"][0].update(premises=[{"source_id": "x", "text": "z" * 601}]),
    lambda d: d.update(kind="real_accuracy"),
])
def test_invalid_eval_cases_are_rejected(mutation):
    data = source_data()
    mutation(data)
    with pytest.raises(ValueError):
        parse(data)


def test_size_and_duplicate_json_key_limits():
    with pytest.raises(ValueError, match="byte limit"):
        validate_dataset(b"x" * (MAX_DATASET_BYTES + 1))
    with pytest.raises(ValueError, match="schema"):
        validate_dataset(b'{"dataset_id":"a","dataset_id":"b"}')


def test_no_known_prediction_returns_null_conditional_accuracy():
    class Provider:
        def propose(self, request):
            return proposal(request, "unknown")
    result = evaluate_dataset(parse(source_data()), "test", Provider())
    assert result["non_unknown_proposals"] == 0
    assert result["accuracy_on_non_unknown_proposals"] is None
    with pytest.raises(ValueError, match="no cases"):
        evaluate_dataset(parse(source_data()), "train", Provider())
