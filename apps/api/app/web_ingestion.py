"""Persist an explicitly fetched web source using existing evidence storage."""
import hashlib
import json
from datetime import datetime, timezone

from sqlalchemy import select, text

from .evidence_repository import SourceInput, UncertainCommitError, commit_with_finalized_files, create_source_with_records
from .ingestion import CHUNKING_VERSION, chunk_article
from .models import EvidenceSource, Job
from .source_extraction import extract_source


class LeaseExpired(RuntimeError):
    """A worker may no longer commit evidence for this job."""


def ingest_web_source(factory, store, fetched, *, title: str, visibility: str, owner_scope: str | None, lease=None, discovery_provider: str | None = None):
    """Store original bytes and passages atomically per source, retaining old files."""
    if visibility not in {"public", "private"} or (visibility == "private" and (not owner_scope or not owner_scope.strip())):
        raise ValueError("public or owner-scoped private visibility is required")
    if not isinstance(title, str) or not title.strip() or len(title) > 500:
        raise ValueError("title must be 1 to 500 characters")
    if discovery_provider is not None and discovery_provider not in {"tavily", "serpapi_lens", "wikimedia"}:
        raise ValueError("unsupported discovery provider")
    source_url, license_metadata, extra_provenance = fetched.url, None, {}
    if discovery_provider == "wikimedia":
        from .wikimedia_discovery import revision_provenance
        source_url, license_metadata, extra_provenance = revision_provenance(fetched,title)
        title = title + " (Wikipedia contributors)"
    extracted = extract_source(fetched)
    identity = hashlib.sha256(fetched.url.encode("utf-8")).hexdigest()
    fingerprint = hashlib.sha256(json.dumps({"version": "web-source-v1", "url": fetched.url, "title": title, "body_sha256": extracted.original_sha256, "extraction": extracted.extraction_version, "chunking": CHUNKING_VERSION}, sort_keys=True).encode()).hexdigest()
    if discovery_provider == "wikimedia":
        fingerprint = hashlib.sha256(json.dumps(
            {"content":fingerprint,"provider":discovery_provider,"license":license_metadata,
             "revision":extra_provenance},sort_keys=True).encode()).hexdigest()
    lock_key = json.dumps([visibility, owner_scope, identity], separators=(",", ":"))
    with factory() as session:
        job = None
        if lease is not None:
            investigation_id, lease_token = lease
            job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
            if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
                raise LeaseExpired("worker lease is no longer valid")
        session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:scope, 0))"), {"scope": lock_key})
        existing = session.execute(select(EvidenceSource).where(EvidenceSource.visibility == visibility, EvidenceSource.owner_scope == owner_scope, EvidenceSource.source_identity == identity)).scalar_one_or_none()
        if existing and existing.content_hash == fingerprint:
            return existing.id, "unchanged"
        staged = key = None
        try:
            staged, digest, _ = store.stage_bytes(fetched.body)
            key = store.finalize(staged, digest)
            staged = None
            provenance = {"origin": "web", "article_storage_key": key, "article_sha256": digest, "content_type": fetched.content_type, "extraction_version": extracted.extraction_version, "fetched_at": fetched.fetched_at.isoformat(), "discovery_provider": discovery_provider, **extra_provenance}
            item = SourceInput(source_url, title, fingerprint, visibility, owner_scope, identity,
                              license_metadata=license_metadata, provenance=provenance)
            passages = [(index, value, hashlib.sha256(value.encode()).hexdigest(), CHUNKING_VERSION) for index, value in enumerate(chunk_article(extracted.text))]
            def persist():
                if job is not None and job.lease_expires_at <= datetime.now(timezone.utc):
                    raise LeaseExpired("worker lease expired before persistence")
                result = create_source_with_records(session, item, passages)
                if job is not None and job.lease_expires_at <= datetime.now(timezone.utc):
                    raise LeaseExpired("worker lease expired before commit")
                return result
            source, action = commit_with_finalized_files(session, store, [key], persist)
            return source.id, action
        except UncertainCommitError:
            raise
        except Exception:
            try:
                if staged is not None:
                    store.compensate(None, staged)
                if key is not None:
                    store.compensate(key, None)
            except OSError:
                pass
            raise
