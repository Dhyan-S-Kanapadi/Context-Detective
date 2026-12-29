"""Local adapter mapping and opt-in real model smoke (not a quality benchmark)."""
from dataclasses import replace
import json
import os
import time

import pytest

from app.local_nli import LocalNliProvider, MODEL_FILE, _pinned_bytes, proposal_from_classifier
from app.verification_proposal import evaluate_proposal, provider_identity, VerificationUnavailable
from test_verification_proposal import IMAGE, TEXT, INPUT


def test_text_inference_preserves_conflicts_without_claiming_visual_check():
    supports = [replace(TEXT, evidence_id=f"p{i}") for i in range(5)]
    opposing = replace(TEXT, evidence_id="opposing", excerpt="Opposite statement")
    request = replace(INPUT, evidence=tuple(supports + [opposing, IMAGE]))
    calls = []

    def classify(premise, claim):
        calls.append((premise, claim))
        return "contradiction" if premise == opposing.excerpt else "entailment"

    raw = proposal_from_classifier(request, classify)
    proposal = json.loads(raw)
    assert proposal["checks"][0]["status"] == "conflicting"
    assert len(proposal["checks"][0]["citations"]) == 3
    assert {row["relationship"] for row in proposal["checks"][0]["citations"]} == {"supports", "contradicts"}
    assert all(c["status"] == "unknown" for c in proposal["checks"][1:])
    assert IMAGE.excerpt not in {pair[0] for pair in calls}
    result = evaluate_proposal(request, raw)
    assert result["status"] == "conflicting" and result["public_verdict"] == "insufficient_evidence"


@pytest.mark.parametrize("label", [None, "neutral"])
def test_neutral_or_overlong_text_is_unknown(label):
    proposal = json.loads(proposal_from_classifier(INPUT, lambda *_: label))
    assert all(check["status"] == "unknown" and check["citations"] == []
               for check in proposal["checks"])


def test_unexpected_classifier_label_unavailable():
    with pytest.raises(VerificationUnavailable):
        proposal_from_classifier(INPUT, lambda *_: "supported")


def test_local_artifact_hash_mismatch_fails_before_runtime(tmp_path):
    path = tmp_path / MODEL_FILE
    path.parent.mkdir()
    path.write_bytes(b"not the pinned model")
    with pytest.raises(ValueError, match="does not match pinned SHA-256"):
        _pinned_bytes(tmp_path, MODEL_FILE)


def test_model_identity_is_pinned():
    metadata = provider_identity(LocalNliProvider.__new__(LocalNliProvider))
    assert metadata["model"] == "cross-encoder/nli-deberta-v3-xsmall"
    assert len(metadata["artifact_sha256"]) == 64 and len(metadata["revision"]) == 40


@pytest.fixture(scope="session")
def real_model():
    path = os.getenv("NLI_TEST_MODEL_DIRECTORY")
    if not path:
        pytest.skip("local pinned NLI model directory required")
    return LocalNliProvider(path)


def test_real_local_nli_on_synthetic_pairs(real_model):
    cases = [
        ("The park is closed.", "The park is closed.", "entailment"),
        ("The park is closed.", "The park is open.", "contradiction"),
        ("A dog is sleeping.", "The park is open.", "neutral"),
    ]
    actual = [real_model._classify(premise, claim, time.monotonic() + 30)
              for premise, claim, _ in cases]
    assert actual == [case[2] for case in cases]
    request = replace(INPUT, claim="The park is open.",
                      evidence=(replace(TEXT, excerpt="The park is closed."),))
    result = evaluate_proposal(request, real_model.propose(request))
    assert result["checks"][0]["status"] == "contradicts"
    assert result["public_verdict"] == "insufficient_evidence"


def test_real_tokenizer_does_not_truncate_long_claim(real_model):
    assert real_model._classify("The park is closed.", "word " * 600, time.monotonic() + 5) is None
    with pytest.raises(VerificationUnavailable, match="budget exhausted"):
        real_model._classify("The park is closed.", "The park is open.", time.monotonic() - 1)
