import uuid
from dataclasses import dataclass
from sqlalchemy import select
from .models import EvidenceImage, EvidencePassage, EvidenceSource

def commit_with_finalized_files(session, store, finalized_keys, operation):
    """Commit metadata; on a known failed transaction compensate only this operation's keys."""
    try:
        result = operation()
        session.commit()
        return result
    except Exception:
        session.rollback()
        for key in finalized_keys:
            store.compensate(key, None)
        raise

@dataclass(frozen=True)
class SourceInput:
    source_url: str
    title: str
    content_hash: str
    visibility: str
    owner_scope: str | None

def upsert_source(session, item: SourceInput):
    if item.visibility == "private" and not item.owner_scope:
        raise ValueError("private evidence requires an owner")
    identity = item.source_url
    found = session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == item.owner_scope, EvidenceSource.visibility == item.visibility, EvidenceSource.source_identity == identity)).scalar_one_or_none()
    if found:
        if found.content_hash == item.content_hash: return found, "unchanged"
        found.title, found.content_hash = item.title, item.content_hash
        return found, "updated"
    source = EvidenceSource(owner_scope=item.owner_scope, visibility=item.visibility, source_url=item.source_url, source_identity=identity, title=item.title, content_hash=item.content_hash)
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
