import hashlib
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from PIL import Image
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker

from app.embeddings import EmbeddingIdentity, cache_or_link
from app.models import EmbeddingCache, EvidenceArtifact, EvidencePassage, EvidenceSource, Investigation, Job, UploadedAsset
from app.worker import DefaultRunner, finish_job

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="PostgreSQL test URL required")


def test_worker_stores_scoped_retrieval_but_no_verdict(tmp_path):
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    class Provider:
        identity = EmbeddingIdentity("worker-test", token, 512, "v1")
        def __init__(self): self.seen = []
        def segment_text(self, text): return ["synthetic", "blue image"]
        def embed_texts(self, texts):
            self.seen.extend(texts)
            return [[1.0] + [0.0] * 511 for _ in texts]
    provider = Provider()
    image = tmp_path / "image.png"; Image.new("RGB", (4, 4), "blue").save(image)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    with factory.begin() as session:
        investigation = Investigation(owner_scope=token, claim="synthetic blue image", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", lease_token=token, lease_expires_at=datetime.now(timezone.utc) + timedelta(minutes=2), attempt=1))
        session.add(UploadedAsset(investigation_id=investigation_id, storage_key="image.png", sha256=digest, media_type="image/png", byte_size=image.stat().st_size))
        source = EvidenceSource(source_identity=token, source_url="https://example.test/" + token, title="synthetic", content_hash=digest, visibility="private", owner_scope=token)
        session.add(source); session.flush(); source_id = source.id
        passage = EvidencePassage(source_id=source.id, position=0, text="synthetic blue image", content_hash=digest, chunking_version="test")
        session.add(passage); session.flush()
        cache_or_link(session, provider, digest, "text", [1.0] + [0.0] * 511, passage_id=passage.id, segment_index=0)
    try:
        discovery_calls = []
        runner = DefaultRunner(factory, provider, str(tmp_path), lambda *args: discovery_calls.append(args))
        report, error = runner.run(investigation_id, token)
        assert report is None and error["code"] == "pipeline_not_implemented"
        assert provider.seen == ["synthetic", "blue image"]
        assert discovery_calls == [("synthetic blue image", token, investigation_id, token)]
        with factory() as session:
            artifacts = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id)).scalars().all()
            assert len(artifacts) == 1
            assert artifacts[0].payload["candidates"][0]["source_id"] == str(source_id)
            assert "Long-claim segment vectors are averaged." in artifacts[0].payload["limitations"]
        runner.run(investigation_id, "stale-token")
        with factory.begin() as session:
            session.get(Job, investigation_id).lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        runner.run(investigation_id, token)
        with factory() as session:
            assert len(session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id)).scalars().all()) == 1
            assert finish_job(session, investigation_id, token, None, {"code": "pipeline_not_implemented"}) is False
        assert len(discovery_calls) == 1
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
            session.execute(delete(EvidenceSource).where(EvidenceSource.id == source_id))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_worker_embeds_and_records_discovered_private_source(tmp_path):
    from app.discovery_service import DiscoveryResult
    from app.evidence_storage import EvidenceStore
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    class Provider:
        identity = EmbeddingIdentity("worker-web-test", token, 512, "v1")
        def segment_text(self, text): return [text]
        def embed_texts(self, texts): return [[1.0] + [0.0] * 511 for _ in texts]
    provider = Provider()
    image = tmp_path / "image.png"; Image.new("RGB", (4, 4), "blue").save(image)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    with factory.begin() as session:
        investigation = Investigation(owner_scope=token, claim="synthetic discovered evidence", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", lease_token=token, lease_expires_at=datetime.now(timezone.utc) + timedelta(minutes=2), attempt=1))
        session.add(UploadedAsset(investigation_id=investigation_id, storage_key="image.png", sha256=digest, media_type="image/png", byte_size=image.stat().st_size))
        source = EvidenceSource(source_identity=token, source_url="https://example.test/" + token, title="discovered", content_hash=digest, visibility="private", owner_scope=token)
        session.add(source); session.flush(); source_id = source.id
        session.add(EvidencePassage(source_id=source.id, position=0, text="synthetic discovered evidence", content_hash=digest, chunking_version="test"))
    try:
        discovery = lambda *args: DiscoveryResult((source_id,), 0, 0)
        runner = DefaultRunner(factory, provider, str(tmp_path), discovery, EvidenceStore(str(tmp_path / "evidence")))
        report, error = runner.run(investigation_id, token)
        assert report is None and error["code"] == "pipeline_not_implemented"
        with factory() as session:
            artifact = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id, EvidenceArtifact.kind == "web_retrieval")).scalar_one()
            assert artifact.payload["candidates"][0]["source_id"] == str(source_id)
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
            session.execute(delete(EvidenceSource).where(EvidenceSource.id == source_id))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))
