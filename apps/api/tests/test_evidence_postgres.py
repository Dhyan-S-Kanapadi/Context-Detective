"""PostgreSQL-only transactional evidence persistence tests.

Set POSTGRES_TEST_DATABASE_URL to a disposable migrated PostgreSQL database.
SQLite is intentionally not supported here.
"""
import os
import uuid
import hashlib
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.evidence_repository import SourceInput, create_source_with_records
from app.evidence_repository import commit_with_finalized_files
from app.evidence_storage import EvidenceStore
from app.models import EvidenceImage, EvidencePassage, EvidenceSource


DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="POSTGRES_TEST_DATABASE_URL is required for PostgreSQL persistence tests")


def _finalize(store: EvidenceStore, source: Path):
    staged, digest, _ = store.stage(source)
    return store.finalize(staged, digest), digest


def test_source_records_commit_and_repeat_is_idempotent() -> None:
    assert DATABASE_URL and DATABASE_URL.startswith("postgresql")
    engine = create_engine(DATABASE_URL)
    Session = sessionmaker(bind=engine)
    item = SourceInput(f"https://example.com/source/{uuid.uuid4()}", "Synthetic", "a" * 64, "curated", None)
    with Session.begin() as session:
        source, action = create_source_with_records(session, item, [(0, "synthetic text", "b" * 64, "v1")], [("evidence/a.png", "c" * 64, "image/png", 2, 2, None)])
        source_id = source.id
        assert action == "created"
    with Session() as session:
        assert session.get(EvidenceSource, source_id)
        assert session.query(EvidencePassage).filter_by(source_id=source_id).count() == 1
        assert session.query(EvidenceImage).filter_by(source_id=source_id).count() == 1
    with Session.begin() as session:
        _, action = create_source_with_records(session, item)
        assert action == "unchanged"


def test_private_source_requires_owner() -> None:
    assert DATABASE_URL
    with pytest.raises(ValueError):
        with sessionmaker(bind=create_engine(DATABASE_URL))() as session:
            create_source_with_records(session, SourceInput("https://example.com/private", "Private", "d" * 64, "private", None))


def test_postgres_commit_persists_storage_reference_and_bytes(tmp_path: Path) -> None:
    assert DATABASE_URL
    file = tmp_path / "original.png"; file.write_bytes(b"synthetic-original")
    store = EvidenceStore(str(tmp_path / "storage")); staged, digest, _ = store.stage(file); key = store.finalize(staged, digest)
    Session = sessionmaker(bind=create_engine(DATABASE_URL))
    item = SourceInput(f"https://example.com/{uuid.uuid4()}", "Stored", digest, "curated", None)
    with Session() as session:
        source, _ = commit_with_finalized_files(session, store, [key], lambda: create_source_with_records(session, item, images=[(key, digest, "image/png", 1, 1, None)]))
        source_id = source.id
    with Session() as session:
        assert session.get(EvidenceSource, source_id)
    assert store.read(key) == b"synthetic-original"
    assert hashlib.sha256(store.read(key)).hexdigest() == digest


def test_postgres_failure_compensates_new_finalized_files(tmp_path: Path) -> None:
    assert DATABASE_URL
    store = EvidenceStore(str(tmp_path / "store")); existing = tmp_path / "existing"; existing.write_bytes(b"old")
    new = tmp_path / "new"; new.write_bytes(b"new")
    existing_key, _ = _finalize(store, existing); new_key, digest = _finalize(store, new)
    Session = sessionmaker(bind=create_engine(DATABASE_URL)); url = f"https://example.com/{uuid.uuid4()}"
    with pytest.raises(IntegrityError):
        with Session() as session:
            commit_with_finalized_files(session, store, [new_key], lambda: create_source_with_records(session, SourceInput(url, "Fail", digest, "curated", None), images=[(new_key, digest, "image/png", 1, 1, None), (new_key, digest, "image/png", 1, 1, None)]))
    with Session() as session:
        assert session.query(EvidenceSource).filter_by(source_url=url).count() == 0
    assert store.read(existing_key) == b"old"
    with pytest.raises(FileNotFoundError): store.read(new_key)


def test_postgres_failed_replacement_preserves_original(tmp_path: Path) -> None:
    assert DATABASE_URL
    store = EvidenceStore(str(tmp_path / "store")); old = tmp_path / "old"; old.write_bytes(b"old")
    replacement = tmp_path / "replacement"; replacement.write_bytes(b"replacement")
    old_key, old_hash = _finalize(store, old); new_key, new_hash = _finalize(store, replacement)
    Session = sessionmaker(bind=create_engine(DATABASE_URL)); url = f"https://example.com/{uuid.uuid4()}"
    original = SourceInput(url, "Old", old_hash, "curated", None)
    with Session() as session:
        commit_with_finalized_files(session, store, [old_key], lambda: create_source_with_records(session, original, images=[(old_key, old_hash, "image/png", 1, 1, None)]))
    with pytest.raises(IntegrityError):
        with Session() as session:
            commit_with_finalized_files(session, store, [new_key], lambda: create_source_with_records(session, SourceInput(url, "New", new_hash, "curated", None), images=[(new_key, new_hash, "image/png", 1, 1, None), (new_key, new_hash, "image/png", 1, 1, None)]))
    with Session() as session:
        source = session.query(EvidenceSource).filter_by(source_url=url).one()
        assert source.content_hash == old_hash
    assert store.read(old_key) == b"old"
    with pytest.raises(FileNotFoundError): store.read(new_key)
