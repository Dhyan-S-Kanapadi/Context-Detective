import json
import os
import time

import pytest

from app.local_nli import LocalNliProvider, MODEL_FILE, _pinned_bytes
from app.verification_candidate import CandidateNliProvider, FILES, compare_validation, main
from app.verification_eval import validate_dataset


def test_candidate_does_not_change_default_or_accept_other_checkpoint(tmp_path):
    assert CandidateNliProvider.identity != LocalNliProvider.identity
    assert CandidateNliProvider.files is FILES
    path = tmp_path / MODEL_FILE
    path.parent.mkdir()
    path.write_bytes(b"not the pinned candidate")
    with pytest.raises(ValueError, match="does not match pinned SHA-256"):
        _pinned_bytes(tmp_path, MODEL_FILE, FILES)


def test_candidate_cli_refuses_unpinned_dataset_before_model_init(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("{}")
    assert main(["--dataset", str(dataset), "--model-directory", str(tmp_path),
                 "--output", str(tmp_path / "result.json")]) == 1
    assert not (tmp_path / "result.json").exists()


def test_comparison_scores_only_validation():
    cases = [
        {"case_id": split, "group_id": split, "split": split, "claim": "claim "+split,
         "premises": [{"source_id": split, "text": "premise "+split}], "expected": "supports"}
        for split in ("validation", "test")
    ]
    dataset = validate_dataset(json.dumps({"dataset_id":"fixture", "version":"1", "kind":"synthetic_fixture",
                                          "cases":cases}).encode())
    calls = []
    class Provider:
        budget_seconds = 1
        def score(self, premise, hypothesis, deadline):
            calls.append((premise, hypothesis))
            return "entailment", 1.0
    result = compare_validation(dataset, Provider())
    assert calls == [("premise validation", "claim validation")]
    assert result["baseline"]["correct"] == 1


def test_real_candidate_model_wiring():
    model = os.getenv("NLI_TEST_CANDIDATE_DIRECTORY")
    if not model:
        pytest.skip("local pinned base NLI model directory required")
    provider = CandidateNliProvider(model)
    pairs = [("The park is closed.", "The park is closed.", "entailment"),
             ("The park is closed.", "The park is open.", "contradiction"),
             ("A dog is sleeping.", "The park is open.", "neutral")]
    deadline = time.monotonic() + 30
    actual = [provider.score(a,b,deadline)[0] for a,b,_ in pairs]
    # Pinned model wiring, not a semantic acceptance test. The third pair's
    # gold label is neutral; base incorrectly predicts contradiction. Keep
    # this documented regression observation and do not promote the model.
    assert actual[:2] == [c for _,_,c in pairs[:2]]
    assert pairs[2][2] == "neutral" and actual[2] == "contradiction"
    assert provider.score("The park is closed.", "word "*600, deadline) is None
