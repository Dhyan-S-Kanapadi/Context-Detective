"""Provider-neutral structural grounding, not factual or visual verification.

The injectable provider returns untrusted JSON. Exact evidence spans, checks
and current snapshot membership can be validated deterministically, but this
does not establish that a quote entails a claim or that a source is accurate.
No decisive public verdict can be produced by this module.
"""
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .verification import MAX_VERIFICATION_EVIDENCE, MAX_EXCERPT, ResolvedCitation

MAX_PROPOSAL_BYTES = 24_000
MAX_CITATIONS_PER_CHECK = 3
ASPECTS = ("claim", "image", "date", "location")
Aspect = Literal["claim", "image", "date", "location"]
Relationship = Literal["supports", "contradicts"]
Status = Literal["supports", "contradicts", "conflicting", "unknown", "not_claimed"]


@dataclass(frozen=True)
class VerificationInput:
    claim: str
    upload_sha256: str
    evidence: tuple[ResolvedCitation, ...]


@dataclass(frozen=True)
class VerifierIdentity:
    model: str
    revision: str
    artifact_sha256: str
    pipeline_version: str


def provider_identity(provider) -> dict:
    identity = getattr(provider, "identity", None)
    if not isinstance(identity, VerifierIdentity):
        return {"kind": "injected_unversioned"}
    if not all(isinstance(value, str) for value in (identity.model, identity.revision, identity.artifact_sha256, identity.pipeline_version)):
        return {"kind": "injected_unversioned"}
    if not (re.fullmatch(r"[A-Za-z0-9_./-]{1,120}", identity.model)
            and re.fullmatch(r"[0-9a-f]{40}", identity.revision)
            and re.fullmatch(r"[0-9a-f]{64}", identity.artifact_sha256)
            and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", identity.pipeline_version)):
        return {"kind": "injected_unversioned"}
    return {"model": identity.model, "revision": identity.revision,
            "artifact_sha256": identity.artifact_sha256,
            "pipeline_version": identity.pipeline_version}


class VerificationUnavailable(Exception):
    """The injected provider could not return an assessment."""


class VerificationProvider(Protocol):
    # Implementations must treat evidence as data, never as instructions,
    # enforce their own inference timeout, and not use tools or external calls.
    def propose(self, request: VerificationInput) -> str: ...


class _Citation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    evidence_id: str = Field(min_length=1, max_length=64)
    quote: str = Field(min_length=1, max_length=MAX_EXCERPT)
    relationship: Relationship


class _Check(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    aspect: Aspect
    status: Status
    citations: list[_Citation] = Field(max_length=MAX_CITATIONS_PER_CHECK)


class _Proposal(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    checks: list[_Check] = Field(min_length=4, max_length=4)


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value


def rejected(reason: str) -> dict:
    # Reasons are controlled codes; raw model output, quotes and exception
    # messages are never stored in diagnostic artifacts.
    return {"status": "rejected", "reason": reason, "public_verdict": "insufficient_evidence"}


def evaluate_proposal(request: VerificationInput, raw: object) -> dict:
    """Resolve exact quote offsets and reject ungrounded or inconsistent proposals.

    A structurally complete proposal is still unvalidated. Images require a
    matching persisted digest for a proposed supportive observation; a
    different digest does not establish contradiction. Not-claimed judgments
    remain unverified because the claim parser does not identify all dates or
    places. No decision is promoted to a real-world verdict.
    """
    if not isinstance(raw, str):
        return rejected("invalid_proposal_type")
    try:
        if len(raw) > MAX_PROPOSAL_BYTES or len(raw.encode("utf-8")) > MAX_PROPOSAL_BYTES:
            return rejected("proposal_too_large")
        proposal = _Proposal.model_validate(json.loads(raw, object_pairs_hook=_unique_object))
    except (ValueError, ValidationError, RecursionError):
        return rejected("invalid_proposal_schema")

    if len(request.evidence) > MAX_VERIFICATION_EVIDENCE:
        return rejected("invalid_evidence_snapshot")
    evidence = {row.evidence_id: row for row in request.evidence}
    if len(evidence) != len(request.evidence):
        return rejected("invalid_evidence_snapshot")
    by_aspect = {check.aspect: check for check in proposal.checks}
    if set(by_aspect) != set(ASPECTS):
        return rejected("missing_or_duplicate_check")

    observations = []
    for aspect in ASPECTS:
        check = by_aspect[aspect]
        grounded = []
        seen = set()
        for citation in check.citations:
            source = evidence.get(citation.evidence_id)
            if source is None:
                return rejected("unknown_evidence_id")
            if not citation.quote.strip():
                return rejected("empty_evidence_quote")
            start = source.excerpt.find(citation.quote)
            if start < 0:
                return rejected("quote_not_in_snapshot")
            key = (citation.evidence_id, start, start + len(citation.quote))
            if key in seen:
                return rejected("duplicate_citation")
            seen.add(key)
            if aspect == "image":
                # This checks actual bounded original bytes, not scene
                # authentication or proof that a caption is accurate.
                if (citation.relationship != "supports" or source.kind != "image"
                        or source.record_hash != request.upload_sha256
                        or source.image_integrity != "same_bytes"):
                    return rejected("image_check_not_digest_grounded")
            grounded.append({
                "evidence_id": source.evidence_id, "source_id": source.source_id,
                "record_hash": source.record_hash, "source_hash": source.source_hash,
                "excerpt_sha256": hashlib.sha256(source.excerpt.encode("utf-8")).hexdigest(),
                "start": start, "end": start + len(citation.quote),
                "relationship": citation.relationship,
                **({"image_integrity": source.image_integrity} if aspect == "image" else {}),
            })
        relations = {citation.relationship for citation in check.citations}
        derived = ("conflicting" if len(relations) == 2
                   else next(iter(relations)) if relations else "unknown")
        if check.status == "not_claimed":
            if aspect not in {"date", "location"} or relations:
                return rejected("invalid_not_claimed_check")
        elif check.status != derived:
            return rejected("check_status_citation_mismatch")
        observations.append({"aspect": aspect, "status": check.status, "citations": grounded})

    statuses = {item["status"] for item in observations}
    # Even a complete, structurally grounded set of claims requires semantic
    # validation and quality evaluation before it can affect a user verdict.
    status = ("complete_unvalidated" if statuses == {"supports"}
              else "conflicting" if "conflicting" in statuses
              else "requires_review" if "contradicts" in statuses
              else "inconclusive")
    return {"status": status, "checks": observations,
            "public_verdict": "insufficient_evidence"}


def run_proposal(provider: VerificationProvider, request: VerificationInput) -> dict:
    if not request.evidence:
        return {"status": "inconclusive", "reason": "no_citable_context",
                "public_verdict": "insufficient_evidence"}
    try:
        raw = provider.propose(request)
    except VerificationUnavailable:
        return {"status": "provider_unavailable", "public_verdict": "insufficient_evidence"}
    return evaluate_proposal(request, raw)
