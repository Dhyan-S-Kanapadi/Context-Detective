import json
from pathlib import Path

import pytest

from app.verification_eval import validate_dataset
from app.verification_fever_candidate import classify_logits, compare_validation, verify_files
from app.verification_proposal import VerificationUnavailable


def test_pinned_model_label_order_and_tie_abstention():
    assert classify_logits([3.,1.,0.])==("entailment",2.)
    assert classify_logits([0.,3.,1.])==("neutral",2.)
    assert classify_logits([0.,1.,3.])==("contradiction",2.)
    assert classify_logits([3.,1.,3.])==("neutral",0.)
    with pytest.raises(VerificationUnavailable):
        classify_logits([float("nan"),1.,3.])


def test_candidate_rejects_unpinned_files(tmp_path):
    (tmp_path/"pytorch_model.bin").write_bytes(b"bad")
    with pytest.raises(ValueError,match="pinned candidate"):
        verify_files(tmp_path)


def test_candidate_scores_only_validation_no_ids_or_expected_answer_sent():
    data={"dataset_id":"test","version":"1","kind":"labeled_text_benchmark","cases":[
        {"case_id":"v","group_id":"group-v","split":"validation","claim":"The test is red.",
         "premises":[{"source_id":"source-v","text":"The test is red, not blue."}],"expected":"supports"},
        {"case_id":"t","group_id":"group-t","split":"test","claim":"The park has closed.",
         "premises":[{"source_id":"source-t","text":"The park reopened yesterday."}],"expected":"contradicts"}
    ]}
    calls=[]
    class Fake:
        budget_seconds=30
        def score(self,premise,hypothesis,deadline):
            calls.append((premise,hypothesis))
            return "entailment",3.
    result=compare_validation(validate_dataset(json.dumps(data).encode()),Fake())
    assert calls==[("The test is red, not blue.","The test is red.")]
    assert result["baseline"]["cases"]==1 and result["selective"]["non_unknown"]==1


def test_frozen_fever_policy_accepts_only_matching_validation_bytes():
    from app.verification_fever_holdout import policy_floor
    path=Path(__file__).resolve().parents[3]/"evals/benchmarks/fever_candidate_policy_v1.json"
    raw=path.read_bytes()
    assert policy_floor(raw)==4.702564239501953
    with pytest.raises(ValueError,match="hash mismatch"):
        policy_floor(raw+b" ")
