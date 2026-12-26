import hashlib
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker

from app.evidence_storage import EvidenceStore
from app.models import EvidencePassage, EvidenceSource
from app.safe_fetch import FetchedSource
from app.web_ingestion import ingest_web_source

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="PostgreSQL test URL required")


def test_web_ingestion_preserves_original_and_reimports_idempotently(tmp_path):
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    url = f"https://example.test/{token}"
    source = FetchedSource(url, "text/html", b"<article><p>Synthetic source text.</p></article>")
    store = EvidenceStore(str(tmp_path / "storage"))
    try:
        source_id, action = ingest_web_source(factory, store, source, title="Synthetic", visibility="private", owner_scope=token)
        assert action == "created"
        files = list((store.root / "original").rglob("*"))
        assert ingest_web_source(factory, store, source, title="Synthetic", visibility="private", owner_scope=token) == (source_id, "unchanged")
        assert files == list((store.root / "original").rglob("*"))
        with factory() as session:
            row = session.get(EvidenceSource, source_id)
            assert store.read(row.provenance["article_storage_key"]) == source.body
            assert row.provenance["article_sha256"] == hashlib.sha256(source.body).hexdigest()
            assert row.provenance["fetched_at"] == source.fetched_at.isoformat()
            assert session.execute(select(EvidencePassage).where(EvidencePassage.source_id == source_id)).scalar_one().text == "Synthetic source text."
        changed = FetchedSource(url, "text/html", b"<article>Updated synthetic source.</article>")
        assert ingest_web_source(factory, store, changed, title="Synthetic", visibility="private", owner_scope=token) == (source_id, "updated")
        with factory() as session:
            assert session.execute(select(EvidencePassage).where(EvidencePassage.source_id == source_id)).scalar_one().text == "Updated synthetic source."
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == token))


def test_web_ingestion_requires_private_owner(tmp_path):
    with pytest.raises(ValueError, match="owner"):
        ingest_web_source(None, EvidenceStore(str(tmp_path / "storage")), FetchedSource("https://example.test", "text/plain", b"text"), title="test", visibility="private", owner_scope=None)


def test_database_failure_removes_only_new_original(tmp_path, monkeypatch):
    import app.web_ingestion as web_ingestion
    from sqlalchemy.exc import IntegrityError
    from app.evidence_repository import create_source_with_records

    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    store = EvidenceStore(str(tmp_path / "storage"))
    existing, digest, _ = store.stage_bytes(b"existing")
    existing_key = store.finalize(existing, digest)
    def duplicate_passages(session, item, passages):
        return create_source_with_records(session, item, [passages[0], passages[0]])
    monkeypatch.setattr(web_ingestion, "create_source_with_records", duplicate_passages)
    with pytest.raises(IntegrityError):
        ingest_web_source(factory, store, FetchedSource("https://example.test/" + owner, "text/plain", b"synthetic"), title="test", visibility="private", owner_scope=owner)
    assert store.read(existing_key) == b"existing"
    assert [p for p in (store.root / "original").rglob("*") if p.is_file()] == [store.root / existing_key]
    with factory() as session:
        assert session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == owner)).scalar_one_or_none() is None


def test_discovery_service_persists_private_source(tmp_path):
    from app.discovery_service import discover_and_ingest
    from app.web_discovery import DiscoveryLead
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    url = f"https://example.test/{owner}"
    class Provider:
        def search(self, query, *, limit): return [DiscoveryLead(url, "Synthetic", "untrusted snippet")]
    try:
        result = discover_and_ingest("synthetic query", owner_scope=owner, search_provider=Provider(), factory=factory, store=EvidenceStore(str(tmp_path / "storage")), fetch=lambda address: FetchedSource(address, "text/plain", b"Synthetic evidence text."))
        assert len(result.source_ids) == 1 and result.rejected == 0
        with factory() as session:
            source = session.get(EvidenceSource, result.source_ids[0])
            assert source.visibility == "private" and source.owner_scope == owner
            assert source.provenance["discovery_provider"] == "tavily"
            assert session.execute(select(EvidencePassage).where(EvidencePassage.source_id == source.id)).scalar_one().text == "Synthetic evidence text."
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == owner))


def test_public_image_discovery_persists_private_source(tmp_path):
    from app.discovery_service import discover_public_image_and_ingest
    from app.web_discovery import DiscoveryLead
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    url = f"https://example.test/{owner}"
    class Provider:
        def search_public_image(self, image_url, *, limit):
            assert image_url == "https://example.test/public.png"
            return [DiscoveryLead(url, "Synthetic", "", "serpapi_lens")]
    try:
        store = EvidenceStore(str(tmp_path / "storage"))
        result = discover_public_image_and_ingest(
            "https://example.test/public.png", owner_scope=owner, image_provider=Provider(),
            factory=factory, store=store,
            fetch=lambda address: FetchedSource(address, "text/plain", b"Synthetic image match."))
        assert len(result.source_ids) == 1
        with factory() as session:
            source = session.get(EvidenceSource, result.source_ids[0])
            assert source.visibility == "private" and source.owner_scope == owner
            assert source.provenance["discovery_provider"] == "serpapi_lens"
            assert store.read(source.provenance["article_storage_key"]) == b"Synthetic image match."
            assert session.execute(select(EvidencePassage).where(EvidencePassage.source_id == source.id)).scalar_one().text == "Synthetic image match."
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == owner))


def test_public_image_cli_persists_private_source_in_postgres(tmp_path, monkeypatch, capsys):
    import json
    from app import image_discovery_cli as cli
    from app.discovery_service import discover_public_image_and_ingest
    from app.web_discovery import DiscoveryLead

    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    source_url = f"https://example.test/{owner}"
    store_root = tmp_path / "storage"
    class Provider:
        def search_public_image(self, image_url, *, limit):
            assert image_url == "https://example.test/public.png" and limit == 1
            return [DiscoveryLead(source_url, "Synthetic match", "", "serpapi_lens")]
    def discover(image_url, **kwargs):
        return discover_public_image_and_ingest(
            image_url, **kwargs,
            fetch=lambda url: FetchedSource(url, "text/plain", b"Synthetic image match."))
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
    monkeypatch.setenv("SERPAPI_API_KEY", "synthetic-test-key")
    monkeypatch.setattr(cli, "SerpApiLens", lambda key: Provider())
    monkeypatch.setattr(cli, "discover_public_image_and_ingest", discover)
    try:
        result = cli.main(["--public-image-url", "https://example.test/public.png",
                           "--owner-scope", owner, "--evidence-directory", str(store_root),
                           "--limit", "1", "--confirm-external-request"])
        output = capsys.readouterr()
        assert result == 0
        assert json.loads(output.out) == {"accepted": 1, "rejected": 0, "unchanged": 0, "budget_exhausted": False}
        assert "synthetic-test-key" not in output.out + output.err
        with factory() as session:
            source = session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == owner)).scalar_one()
            assert source.visibility == "private" and source.provenance["discovery_provider"] == "serpapi_lens"
            assert EvidenceStore(str(store_root)).read(source.provenance["article_storage_key"]) == b"Synthetic image match."
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == owner))
        factory.kw["bind"].dispose()


def test_expired_lease_cannot_ingest(tmp_path):
    from datetime import datetime, timedelta, timezone
    from app.models import Investigation, Job
    from app.web_ingestion import LeaseExpired
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    with factory.begin() as session:
        investigation = Investigation(owner_scope=owner, claim="synthetic", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", attempt=1, lease_token=owner, lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1)))
    try:
        store = EvidenceStore(str(tmp_path / "storage"))
        with pytest.raises(LeaseExpired):
            ingest_web_source(factory, store, FetchedSource("https://example.test/" + owner, "text/plain", b"synthetic"), title="test", visibility="private", owner_scope=owner, lease=(investigation_id, owner))
        assert not (store.root / "original").exists()
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))


def test_lease_expiring_after_staging_rolls_back_and_cleans_file(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    import app.web_ingestion as module
    from app.models import Investigation, Job
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    now = datetime.now(timezone.utc)
    class Clock:
        calls = 0
        @classmethod
        def now(cls, tz):
            cls.calls += 1
            return now if cls.calls == 1 else now + timedelta(minutes=5)
    with factory.begin() as session:
        investigation = Investigation(owner_scope=owner, claim="synthetic", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", attempt=1, lease_token=owner, lease_expires_at=now + timedelta(minutes=1)))
    try:
        store = EvidenceStore(str(tmp_path / "storage"))
        monkeypatch.setattr(module, "datetime", Clock)
        with pytest.raises(module.LeaseExpired, match="before persistence"):
            ingest_web_source(factory, store, FetchedSource("https://example.test/" + owner, "text/plain", b"synthetic"), title="test", visibility="private", owner_scope=owner, lease=(investigation_id, owner))
        assert not [p for p in (store.root / "original").rglob("*") if p.is_file()]
        with factory() as session:
            assert session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == owner)).scalar_one_or_none() is None
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))


def test_discovery_checks_owner_and_lease_before_network_calls(tmp_path):
    from datetime import datetime, timedelta, timezone
    from app.discovery_service import discover_and_ingest
    from app.models import Investigation, Job
    from app.web_discovery import DiscoveryLead
    from app.web_ingestion import LeaseExpired
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    calls = []
    with factory.begin() as session:
        investigation = Investigation(owner_scope=owner, claim="synthetic", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", attempt=1, lease_token=owner, lease_expires_at=datetime.now(timezone.utc) + timedelta(minutes=1)))
    class Search:
        def search(self, query, *, limit):
            calls.append("search")
            with factory.begin() as session:
                session.get(Job, investigation_id).lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
            return [DiscoveryLead("https://example.test/a", "Synthetic", "")]
    try:
        with pytest.raises(LeaseExpired):
            discover_and_ingest("synthetic", owner_scope="another-owner", search_provider=Search(), factory=factory, store=None, lease=(investigation_id, owner), fetch=lambda _: calls.append("fetch"))
        assert calls == []
        with pytest.raises(LeaseExpired):
            discover_and_ingest("synthetic", owner_scope=owner, search_provider=Search(), factory=factory, store=None, lease=(investigation_id, owner), fetch=lambda _: calls.append("fetch"))
        assert calls == ["search"]
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))


def test_public_image_discovery_checks_owner_and_lease_before_network_calls(tmp_path):
    from datetime import datetime, timedelta, timezone
    from app.discovery_service import discover_public_image_and_ingest
    from app.models import Investigation, Job
    from app.web_discovery import DiscoveryLead
    from app.web_ingestion import LeaseExpired
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    calls = []
    with factory.begin() as session:
        investigation = Investigation(owner_scope=owner, claim="synthetic", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", attempt=1, lease_token=owner, lease_expires_at=datetime.now(timezone.utc) + timedelta(minutes=1)))
    class Provider:
        def search_public_image(self, image_url, *, limit):
            calls.append("search")
            with factory.begin() as session:
                session.get(Job, investigation_id).lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
            return [DiscoveryLead("https://example.test/a", "Synthetic", "", "serpapi_lens")]
    kwargs = {"image_provider": Provider(), "factory": factory, "store": EvidenceStore(str(tmp_path / "storage")),
              "lease": (investigation_id, owner), "fetch": lambda _: calls.append("fetch")}
    try:
        with pytest.raises(LeaseExpired):
            discover_public_image_and_ingest("https://example.test/public.png", owner_scope="another-owner", **kwargs)
        assert calls == []
        with pytest.raises(LeaseExpired):
            discover_public_image_and_ingest("https://example.test/public.png", owner_scope=owner, **kwargs)
        assert calls == ["search"]
        with pytest.raises(LeaseExpired):
            discover_public_image_and_ingest("https://example.test/public.png", owner_scope=owner, **kwargs)
        assert calls == ["search"]
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))


def test_concurrent_web_ingestion_reuses_same_source_and_file(tmp_path):
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    source = FetchedSource(f"https://example.test/{owner}", "text/plain", b"synthetic concurrent source")
    store = EvidenceStore(str(tmp_path / "storage"))
    barrier = Barrier(2)
    def import_one():
        barrier.wait(timeout=10)
        return ingest_web_source(factory, store, source, title="Synthetic", visibility="private", owner_scope=owner)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: import_one(), range(2)))
        assert sorted(action for _, action in results) == ["created", "unchanged"]
        assert results[0][0] == results[1][0]
        assert len([path for path in (store.root / "original").rglob("*") if path.is_file()]) == 1
        with factory() as session:
            assert len(session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == owner)).scalars().all()) == 1
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == owner))


def test_uncertain_web_commit_retains_finalized_file(tmp_path, monkeypatch):
    """Fault injection: uncertain outcomes must never trigger file deletion."""
    import app.web_ingestion as module
    from app.evidence_repository import UncertainCommitError
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    store = EvidenceStore(str(tmp_path / "storage"))
    finalized = []
    def uncertain(session, operation_store, keys, operation):
        finalized.extend(keys)
        raise UncertainCommitError("synthetic-operation")
    monkeypatch.setattr(module, "commit_with_finalized_files", uncertain)
    source = FetchedSource(f"https://example.test/{owner}", "text/plain", b"synthetic uncertain commit")
    with pytest.raises(UncertainCommitError):
        ingest_web_source(factory, store, source, title="Synthetic", visibility="private", owner_scope=owner)
    assert len(finalized) == 1 and store.read(finalized[0]) == source.body
    with factory() as session:
        assert session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == owner)).scalar_one_or_none() is None
