"""Deterministic, provenance-bound report assembly for the first verification slice.

Retrieval scores, passage text and image captions are untrusted context, not an
assessment of whether the image supports the claim. Until a factual verifier is
implemented, the only permitted verdict here is insufficient_evidence.
"""
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlsplit

from sqlalchemy import and_, or_, select

from .models import EvidenceImage, EvidencePassage, EvidenceSource
from .image_provenance import ImageIntegrity, compare_stored_image
from .retrieval import RetrievalHit

MAX_CITATIONS = 10
MAX_VERIFICATION_EVIDENCE = 20  # up to a passage and image per source
MAX_EXCERPT = 600
MAX_TITLE = 300
MAX_CANDIDATES = 43  # stored + web + image web + independent origins + OCR
BASE_LIMITATIONS = (
    "No validated factual or visual verification provider is configured.",
    "Retrieved passages and captions are unverified context; similarity is not proof.",
    "Source publication timestamps do not establish an image's event date or location.",
)


def _citation_url(value: str) -> bool:
    # This is a rendering boundary, not the network/SSRF fetch guard.
    if not value or len(value) > 2048 or any(ord(c) <= 32 or ord(c) == 127 for c in value):
        return False
    if not re.fullmatch(r"[A-Za-z0-9:/?#\[\]@!$&'()*+,;=%._~-]+", value):
        return False
    if re.search(r"%(?![0-9A-Fa-f]{2})", value):
        return False
    try:
        parsed = urlsplit(value)
        if any(char in parsed.path + parsed.query + parsed.fragment for char in "[]#"):
            return False
        return (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                and parsed.username is None and parsed.password is None
                and (parsed.port is None or 1 <= parsed.port <= 65535))
    except ValueError:
        return False


def _timestamp(value):
    if value is None or value.tzinfo is None or value.utcoffset() is None:
        return None
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class ResolvedCitation:
    """A bounded snapshot of one owner-visible persisted evidence record."""
    evidence_id: str
    source_id: str
    kind: str
    record_hash: str
    source_hash: str
    title: str
    source_url: str
    published_at: str | None
    event_at: str | None
    excerpt: str
    image_integrity: ImageIntegrity = "unverified"


def build_context_report_snapshot(session, *, owner_scope: str, hits: list[RetrievalHit],
                         discovery_unavailable: bool = False,
                         discovery_incomplete: bool = False, image_origin_used: bool = False,
                         evidence_store=None, upload_sha256: str | None = None,
                         ocr_status: str | None = None, ocr_truncated: bool = False) -> tuple[dict, tuple[ResolvedCitation, ...]]:
    """Build a bounded, contract-shaped abstention from current-attempt hits.

    Resolve IDs against owner-visible persisted rows, verify the retrieved
    text/metadata still matches, and use the stored data rather than any
    provider-generated citation. No previous attempt artifacts are consulted.
    One citation per source prevents a long article crowding the report; the
    private verification snapshot can retain one passage and one image per
    source so image provenance does not get lost behind a text match.
    """
    if not owner_scope:
        raise ValueError("owner scope is required for verification")
    evidence = []
    snapshot = []
    seen_sources = set()
    seen_kinds = set()
    omitted = False
    wikimedia_cited = False
    # Preserve current-attempt ranking/order and bound the total DB lookup count.
    for hit in hits[:MAX_CANDIDATES]:
        if len(snapshot) >= MAX_VERIFICATION_EVIDENCE:
            break
        # A candidate must refer to exactly one concrete evidence record.
        if (hit.passage_id is None) == (hit.image_id is None):
            omitted = True
            continue
        kind = "passage" if hit.passage_id is not None else "image"
        source_kind = (hit.source_id, kind)
        if source_kind in seen_kinds:
            continue
        model = EvidencePassage if hit.passage_id is not None else EvidenceImage
        record_id = hit.passage_id if hit.passage_id is not None else hit.image_id
        row = session.execute(
            select(EvidenceSource, model)
            .join(model, model.source_id == EvidenceSource.id)
            .where(
                EvidenceSource.id == hit.source_id,
                model.id == record_id,
                or_(EvidenceSource.visibility == "public",
                    and_(EvidenceSource.visibility == "private",
                         EvidenceSource.owner_scope == owner_scope)),
            )
        ).one_or_none()
        if row is None:
            omitted = True
            continue
        source, record = row
        excerpt = record.text if hit.passage_id is not None else record.caption
        retrieved_excerpt = hit.passage_text if hit.passage_id is not None else hit.caption
        if (source.title != hit.title or source.source_url != hit.source_url
                or excerpt != retrieved_excerpt or not _citation_url(source.source_url)
                or not source.title[:MAX_TITLE].strip()):
            omitted = True
            continue
        citable_excerpt = (excerpt or "")[:MAX_EXCERPT]
        if not citable_excerpt.strip() and kind == "passage":
            omitted = True
            continue
        # An image without a caption can still have its bytes checked, but
        # it cannot be a public quote or ground a textual proposal.
        if citable_excerpt.strip() and len(evidence) < MAX_CITATIONS and source.id not in seen_sources:
            evidence.append({
                "id": str(record.id),
                "title": source.title[:MAX_TITLE],
                "source_url": source.source_url,
                # Stored images do not have a verified public image URL.
                "image_url": None,
                "published_at": _timestamp(source.publication_at),
                "excerpt": citable_excerpt,
                "relationship": "context",
            })
            seen_sources.add(source.id)
            if (isinstance(source.provenance, dict)
                    and source.provenance.get("discovery_provider") == "wikimedia"
                    and isinstance(source.license_metadata, dict)
                    and source.license_metadata.get("license") == "CC-BY-SA-4.0"):
                wikimedia_cited = True
        integrity = ("not_applicable" if kind == "passage" else
                     compare_stored_image(evidence_store, storage_key=record.storage_key,
                                          recorded_sha256=record.content_hash, upload_sha256=upload_sha256))
        snapshot.append(ResolvedCitation(
            evidence_id=str(record.id), source_id=str(source.id),
            kind=kind,
            record_hash=record.content_hash, source_hash=source.content_hash,
            title=source.title[:MAX_TITLE], source_url=source.source_url,
            published_at=_timestamp(source.publication_at), event_at=_timestamp(source.event_at),
            excerpt=citable_excerpt, image_integrity=integrity,
        ))
        seen_kinds.add(source_kind)

    limitations = list(BASE_LIMITATIONS)
    if wikimedia_cited:
        limitations.append("Wikipedia article excerpts: Wikipedia contributors, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); extracted and segmented. See linked revision and terms for attribution and exceptions.")
    if image_origin_used:
        limitations.append("Visual-origin candidates were retrieved independently of the claim; similarity does not establish identity.")
    if ocr_status == "recognized":
        limitation = "Local OCR extracted screenshot text as unverified retrieval context; it is not evidence of claim truth."
        if ocr_truncated:
            limitation += " Extracted text was bounded and may be incomplete."
        limitations.append(limitation)
    elif ocr_status is not None:
        limitations.append("Local OCR did not obtain usable screenshot text; the original claim retrieval remains independent.")
    if discovery_unavailable:
        limitations.append("At least one configured external discovery provider was unavailable.")
    if discovery_incomplete:
        limitations.append("External discovery reached its configured processing budget.")
    if any(item.image_integrity in {"corrupt_bytes", "unavailable", "unverified"}
           for item in snapshot if item.kind == "image"):
        limitations.append("Some stored image originals could not be integrity-checked.")
    if any(item.kind == "image" and not item.excerpt.strip() for item in snapshot):
        limitations.append("Some stored image originals lack a citable caption.")
    if omitted:
        limitations.append("Some candidates could not be safely resolved to current visible evidence.")
    if len(hits) > MAX_CANDIDATES or len(evidence) == MAX_CITATIONS:
        if omitted:
            limitations[-1] += " Only a bounded selection of retrieved context is shown."
        else:
            limitations.append("Only a bounded selection of retrieved context is shown.")
    if len(limitations) > 10:
        limitations[9:] = [" ".join(limitations[9:])]
    summary = (
        "Potentially relevant context was retrieved, but it has not been factually or visually verified."
        if evidence else
        "No safely citable context was available; the claim and image have not been verified."
    )
    return {"verdict": "insufficient_evidence", "summary": summary,
            "evidence": evidence, "limitations": limitations}, tuple(snapshot)


def build_context_report(session, **kwargs) -> dict:
    report, _ = build_context_report_snapshot(session, **kwargs)
    return report


def validate_context_report(report: object) -> bool:
    """Fail closed at the job's persistence boundary.

    The current runner only has a context-report path. A future factual
    verifier must install its own grounding gate before decisive verdicts can
    be persisted. This guard never attempts to evaluate truth from citations.
    """
    if not isinstance(report, dict) or set(report) != {"verdict", "summary", "evidence", "limitations"}:
        return False
    if report["verdict"] != "insufficient_evidence":
        return False
    if not isinstance(report["summary"], str) or not report["summary"].strip() or len(report["summary"]) > 1000:
        return False
    limitations = report["limitations"]
    if (not isinstance(limitations, list) or not 1 <= len(limitations) <= 10
            or any(not isinstance(item, str) or not item.strip() or len(item) > 500 for item in limitations)
            or not all(item in limitations for item in BASE_LIMITATIONS)):
        return False
    records = report["evidence"]
    if not isinstance(records, list) or len(records) > MAX_CITATIONS:
        return False
    ids = set()
    for item in records:
        if not isinstance(item, dict) or set(item) != {
            "id", "title", "source_url", "image_url", "published_at", "excerpt", "relationship"
        }:
            return False
        if item["relationship"] != "context" or item["image_url"] is not None:
            return False
        if not isinstance(item["id"], str) or not item["id"] or item["id"] in ids:
            return False
        ids.add(item["id"])
        if not isinstance(item["title"], str) or not item["title"].strip() or len(item["title"]) > MAX_TITLE:
            return False
        if not isinstance(item["excerpt"], str) or not item["excerpt"].strip() or len(item["excerpt"]) > MAX_EXCERPT:
            return False
        if not isinstance(item["source_url"], str) or not _citation_url(item["source_url"]):
            return False
        timestamp = item["published_at"]
        if timestamp is not None:
            if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
                return False
            try:
                if _timestamp(datetime.fromisoformat(timestamp)) != timestamp:
                    return False
            except ValueError:
                return False
    return True
