"""Internal, typed milestone-3 pipeline records; none are public verdicts."""
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class PreparedClaim:
    original_claim: str
    normalized_claim: str
    request_at: datetime
    timezone: str
    image_reference: str
    image_sha256: str
    perceptual_hash: str
    extracted_text: str | None = None
    extraction_method: str = "claim_only"
    limitations: tuple[str, ...] = ("No OCR or vision provider configured.",)


@dataclass(frozen=True)
class QueryBundle:
    claim: PreparedClaim
    keywords: tuple[str, ...]
    claimed_dates: tuple[str, ...] = ()
    claimed_locations: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvidenceSource:
    id: str
    source_url: str
    title: str
    published_at: datetime | None = None


@dataclass(frozen=True)
class EvidencePassage:
    id: str
    source_id: str
    text: str
    content_hash: str


@dataclass(frozen=True)
class EvidenceImage:
    id: str
    source_id: str
    storage_key: str
    content_hash: str


@dataclass(frozen=True)
class RetrievalCandidate:
    evidence_id: str
    source_id: str
    methods: tuple[str, ...]
    scores: dict[str, float]
    provenance: str | None = None


@dataclass(frozen=True)
class RetrievalAssessment:
    candidates: tuple[RetrievalCandidate, ...] = ()
    needs_web_search: bool = True
    reasons: tuple[str, ...] = ("Stored retrieval is not implemented.",)
