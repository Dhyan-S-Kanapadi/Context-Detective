"""Synthetic structural grounding tests, not a semantic quality benchmark."""
from dataclasses import replace
import hashlib
import json

import pytest

from app.verification import ResolvedCitation
from app.verification_proposal import (
    ASPECTS, MAX_PROPOSAL_BYTES, VerificationInput, VerificationUnavailable,
    evaluate_proposal, run_proposal,
)

DIGEST = "a" * 64
IMAGE = ResolvedCitation("image", "source-image", "image", DIGEST, "b" * 64,
                         "Caption", "https://example.test/image", None, None, "An uploaded image.", "same_bytes")
TEXT = ResolvedCitation("passage", "source-text", "passage", "c" * 64, "d" * 64,
                        "Article", "https://example.test/text", None, None,
                        "The event happened on 1 January 2026 in a synthetic park.")
INPUT = VerificationInput("Synthetic claim", DIGEST, (IMAGE, TEXT))


def quote(record, relationship="supports", span=None):
    return {"evidence_id": record.evidence_id, "quote": span or record.excerpt,
            "relationship": relationship}


def synthetic_proposal():
    return {"checks": [
        {"aspect": "claim", "status": "supports", "citations": [quote(TEXT, span="The event happened")]},
        {"aspect": "image", "status": "supports", "citations": [quote(IMAGE)]},
        {"aspect": "date", "status": "supports", "citations": [quote(TEXT, span="1 January 2026")]},
        {"aspect": "location", "status": "supports", "citations": [quote(TEXT, span="synthetic park")]},
    ]}


def test_complete_structural_proposal_never_enables_a_decisive_verdict():
    result = evaluate_proposal(INPUT, json.dumps(synthetic_proposal()))
    assert result["status"] == "complete_unvalidated"
    assert result["public_verdict"] == "insufficient_evidence"
    assert [item["aspect"] for item in result["checks"]] == list(ASPECTS)
    citation = result["checks"][2]["citations"][0]
    assert TEXT.excerpt[citation["start"]:citation["end"]] == "1 January 2026"
    assert citation["source_id"] == TEXT.source_id
    assert citation["record_hash"] == TEXT.record_hash
    assert citation["source_hash"] == TEXT.source_hash
    assert citation["excerpt_sha256"] == hashlib.sha256(TEXT.excerpt.encode()).hexdigest()
    assert "1 January 2026" not in json.dumps(result)


@pytest.mark.parametrize(("mutation", "reason"), [
    (lambda p: p.update(verdict="supported"), "invalid_proposal_schema"),
    (lambda p: p["checks"][1].update(aspect="claim"), "missing_or_duplicate_check"),
    (lambda p: p["checks"][0]["citations"][0].update(evidence_id="unknown"), "unknown_evidence_id"),
    (lambda p: p["checks"][0]["citations"][0].update(quote="invented quote"), "quote_not_in_snapshot"),
    (lambda p: p["checks"][0]["citations"].append(p["checks"][0]["citations"][0]), "duplicate_citation"),
    (lambda p: p["checks"][0].update(citations=[]), "check_status_citation_mismatch"),
    (lambda p: p["checks"][0].update(status="contradicts"), "check_status_citation_mismatch"),
    (lambda p: p["checks"][0].update(status="not_claimed", citations=[]), "invalid_not_claimed_check"),
    (lambda p: p["checks"][1].update(citations=[quote(TEXT)]), "image_check_not_digest_grounded"),
    (lambda p: p["checks"][1].update(status="contradicts", citations=[quote(IMAGE, "contradicts")]),
     "image_check_not_digest_grounded"),
    (lambda p: p["checks"][0]["citations"][0].update(quote=" "), "empty_evidence_quote"),
])
def test_rejects_untrusted_inconsistent_proposals(mutation, reason):
    proposal = synthetic_proposal()
    mutation(proposal)
    result = evaluate_proposal(INPUT, json.dumps(proposal))
    assert result == {"status": "rejected", "reason": reason, "public_verdict": "insufficient_evidence"}


def test_different_digest_is_not_an_image_match_or_a_contradiction():
    request = replace(INPUT, evidence=(replace(IMAGE, record_hash="e" * 64), TEXT))
    result = evaluate_proposal(request, json.dumps(synthetic_proposal()))
    assert result["reason"] == "image_check_not_digest_grounded"


@pytest.mark.parametrize(("status", "relationships", "expected"), [
    ("unknown", [], "inconclusive"),
    ("not_claimed", [], "inconclusive"),
    ("contradicts", ["contradicts"], "requires_review"),
    ("conflicting", ["supports", "contradicts"], "conflicting"),
])
def test_explicit_uncertainty_and_conflicts_abstain(status, relationships, expected):
    proposal = synthetic_proposal()
    quotes = [quote(TEXT, r, span=span) for r, span in zip(relationships, ["1 January", "synthetic park"])]
    proposal["checks"][2].update(status=status, citations=quotes)
    result = evaluate_proposal(INPUT, json.dumps(proposal))
    assert result["status"] == expected
    assert result["public_verdict"] == "insufficient_evidence"


@pytest.mark.parametrize("raw", [
    None, {"checks": []}, "not json", '{"checks":[],"checks":[]}',
    "[" * 1500 + "]" * 1500, "x" * (MAX_PROPOSAL_BYTES + 1),
    "é" * (MAX_PROPOSAL_BYTES // 2 + 1), "\ud800",
])
def test_invalid_proposal_encoding_is_sanitized(raw):
    assert evaluate_proposal(INPUT, raw)["status"] == "rejected"


def test_provider_unavailable_and_no_context_are_distinct():
    class Provider:
        calls = 0
        def propose(self, request):
            self.calls += 1
            raise VerificationUnavailable("secret provider details")

    provider = Provider()
    empty = replace(INPUT, evidence=())
    assert run_proposal(provider, empty)["reason"] == "no_citable_context"
    assert provider.calls == 0
    assert run_proposal(provider, INPUT) == {
        "status": "provider_unavailable", "public_verdict": "insufficient_evidence",
    }
    assert provider.calls == 1


@pytest.mark.parametrize("status", ["unverified", "unavailable", "corrupt_bytes", "different_bytes"])
def test_image_metadata_hash_alone_does_not_ground_a_positive_observation(status):
    request = replace(INPUT, evidence=(replace(IMAGE, image_integrity=status), TEXT))
    result = evaluate_proposal(request, json.dumps(synthetic_proposal()))
    assert result["reason"] == "image_check_not_digest_grounded"
    assert result["public_verdict"] == "insufficient_evidence"
