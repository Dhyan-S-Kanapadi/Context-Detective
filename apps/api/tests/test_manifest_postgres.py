"""PostgreSQL integration coverage for local manifest ingestion."""
import hashlib
import json
import os
import uuid
from pathlib import Path

import pytest
from PIL import Image
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker

from app.evidence_storage import EvidenceStore
from app.ingestion import ingest_records, prepare_manifest
from app.models import EvidenceImage, EvidencePassage, EvidenceSource

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="POSTGRES_TEST_DATABASE_URL is required")


def _manifest(root: Path, identity: str, caption="synthetic") -> Path:
    (root / "article.txt").write_text("Synthetic article bytes for manifest testing.", encoding="utf-8")
    Image.new("RGB", (2, 2), "blue").save(root / "image.png")
    path = root / "manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "records": [{"source_identity": identity, "source_url": f"https://example.test/{identity}", "title": "Synthetic source", "article_path": "article.txt", "images": [{"path": "image.png", "caption": caption}], "publication_at": "2026-01-01T00:00:00Z", "provenance": {"kind": "synthetic"}}]}), encoding="utf-8")
    return path


def _cleanup(factory, identity: str) -> None:
    with factory.begin() as session:
        session.execute(delete(EvidenceSource).where(EvidenceSource.source_identity == identity))


def test_manifest_postgres_created_unchanged_updated_and_bytes(tmp_path: Path) -> None:
    assert DATABASE_URL
    identity = f"manifest-{uuid.uuid4().hex[:20]}"; factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    store = EvidenceStore(str(tmp_path / "store")); manifest = _manifest(tmp_path, identity)
    try:
        records = prepare_manifest(manifest, tmp_path, store)
        assert ingest_records(records, factory, store, tmp_path, "public", None).created == 1
        assert ingest_records(records, factory, store, tmp_path, "public", None).unchanged == 1
        records = prepare_manifest(_manifest(tmp_path, identity, "changed caption"), tmp_path, store)
        assert ingest_records(records, factory, store, tmp_path, "public", None).updated == 1
        with factory() as session:
            source = session.query(EvidenceSource).filter_by(source_identity=identity).one()
            assert session.query(EvidencePassage).filter_by(source_id=source.id).count() == 1
            image = session.query(EvidenceImage).filter_by(source_id=source.id).one()
            assert image.caption == "changed caption"
            assert hashlib.sha256(store.read(image.storage_key)).hexdigest() == image.content_hash
            assert store.read(source.provenance["article_storage_key"]) == (tmp_path / "article.txt").read_bytes()
    finally:
        _cleanup(factory, identity)


def test_manifest_private_scope_and_distinct_provenance(tmp_path: Path) -> None:
    assert DATABASE_URL
    identity = f"manifest-{uuid.uuid4().hex[:20]}"; factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    first_root, second_root = tmp_path / "first", tmp_path / "second"; first_root.mkdir(); second_root.mkdir()
    first, second = EvidenceStore(str(first_root / "store")), EvidenceStore(str(second_root / "store"))
    try:
        assert ingest_records(prepare_manifest(_manifest(first_root, identity), first_root, first), factory, first, first_root, "private", "owner-a").created == 1
        assert ingest_records(prepare_manifest(_manifest(second_root, identity), second_root, second), factory, second, second_root, "private", "owner-b").created == 1
        with factory() as session:
            assert session.query(EvidenceSource).filter_by(source_identity=identity).count() == 2
    finally:
        _cleanup(factory, identity)
