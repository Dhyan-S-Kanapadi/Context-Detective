"""PostgreSQL-only transactional evidence persistence tests.

Set POSTGRES_TEST_DATABASE_URL to a disposable migrated PostgreSQL database.
SQLite is intentionally not supported here.
"""
import os
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.evidence_repository import SourceInput, create_source_with_records
from app.models import EvidenceImage, EvidencePassage, EvidenceSource


DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="POSTGRES_TEST_DATABASE_URL is required for PostgreSQL persistence tests")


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
