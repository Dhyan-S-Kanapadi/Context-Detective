import uuid
from dataclasses import dataclass
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from .models import EvidenceImage, EvidencePassage, EvidenceSource

def _compensate_finalized_files(store, finalized_keys):
    """Best-effort cleanup must never obscure the database failure."""
    for key in finalized_keys:
        try:
            store.compensate(key, None)
        except Exception:
            pass


def _rollback_safely(session):
    """Return the client session to a usable state without hiding the cause."""
    try:
        session.rollback()
    except Exception:
        pass


def commit_with_finalized_files(session, store, finalized_keys, operation, operation_id=None):
    """Commit metadata and compensate only when a rollback is certain.

    Errors before ``commit`` cannot have committed metadata. PostgreSQL reports
    constraint rejection as ``IntegrityError``; all other commit errors are
    treated as uncertain because a lost connection can occur after the server
    commits but before the client receives acknowledgement.
    """
    operation_id = operation_id or uuid.uuid4().hex
    try:
        result = operation()
    except Exception:
        _rollback_safely(session)
        _compensate_finalized_files(store, finalized_keys)
        raise

    try:
        session.commit()
        return result
    except IntegrityError:
        _rollback_safely(session)
        _compensate_finalized_files(store, finalized_keys)
        raise
    except Exception as exc:
        # rollback only resets the client session; it cannot prove COMMIT failed.
        _rollback_safely(session)
        try:
            store.record_reconciliation_needed(operation_id, finalized_keys, type(exc).__name__)
        except Exception:
            pass
        raise UncertainCommitError(operation_id) from exc


class UncertainCommitError(RuntimeError):
    """The server may have committed metadata after the client lost contact."""

@dataclass(frozen=True)
class SourceInput:
    source_url: str
    title: str
    content_hash: str
    visibility: str
    owner_scope: str | None
    source_identity: str | None = None
    publication_at: object | None = None
    event_at: object | None = None
    license_metadata: dict | None = None
    provenance: dict | None = None

def upsert_source(session, item: SourceInput):
    if item.visibility == "private" and not item.owner_scope:
        raise ValueError("private evidence requires an owner")
    identity = item.source_identity or item.source_url
    found = session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == item.owner_scope, EvidenceSource.visibility == item.visibility, EvidenceSource.source_identity == identity)).scalar_one_or_none()
    if found:
        if found.content_hash == item.content_hash: return found, "unchanged"
        found.title, found.content_hash = item.title, item.content_hash
        found.source_url, found.publication_at, found.event_at = item.source_url, item.publication_at, item.event_at
        found.license_metadata, found.provenance = item.license_metadata, item.provenance
        return found, "updated"
    source = EvidenceSource(owner_scope=item.owner_scope, visibility=item.visibility, source_url=item.source_url, source_identity=identity, title=item.title, content_hash=item.content_hash, publication_at=item.publication_at, event_at=item.event_at, license_metadata=item.license_metadata, provenance=item.provenance)
    session.add(source); session.flush()
    return source, "created"

def create_source_with_records(session, item: SourceInput, passages=(), images=()):
    source, action = upsert_source(session, item)
    if action == "unchanged":
        return source, action
    if action == "updated":
        session.query(EvidencePassage).filter_by(source_id=source.id).delete()
        session.query(EvidenceImage).filter_by(source_id=source.id).delete()
    for position, text, content_hash, version in passages:
        session.add(EvidencePassage(source_id=source.id, position=position, text=text, content_hash=content_hash, chunking_version=version))
    for key, content_hash, mime, width, height, caption in images:
        session.add(EvidenceImage(source_id=source.id, storage_key=key, content_hash=content_hash, mime_type=mime, width=width, height=height, caption=caption))
    session.flush()
    return source, action
