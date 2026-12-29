import hashlib
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from PIL import Image
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker

from app.embeddings import EmbeddingIdentity, cache_or_link
from app.models import EmbeddingCache, EvidenceArtifact, EvidenceImage, EvidencePassage, EvidenceSource, Investigation, Job, UploadedAsset
from app.worker import DefaultRunner, fail_exhausted_job, finish_job, renew_job_lease

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="PostgreSQL test URL required")


@pytest.mark.parametrize('origin_expired,context_report',[(False,False),(False,True),(True,False),(True,True)])
def test_worker_opt_in_embeds_uploaded_image_and_retrieves_visible_image(tmp_path, monkeypatch, origin_expired, context_report):
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    class Provider:
        identity = EmbeddingIdentity("worker-image-query", token, 512, "v1")
        def __init__(self): self.image_inputs = []
        def segment_text(self, text): return [text]
        def embed_texts(self, texts):
            # A concurrent storage replacement must not change the image that
            # is sent to local image inference after text inference.
            Image.new("RGB", (4, 4), "red").save(image)
            return [[1.0] + [0.0] * 511 for _ in texts]
        def embed_images(self, paths):
            self.image_inputs.extend(decoded.getpixel((0, 0)) for decoded in paths)
            return [[0.0, 1.0] + [0.0] * 510 for _ in paths]
    provider = Provider()
    image = tmp_path / "image.png"
    Image.new("RGB", (4, 4), "blue").save(image)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    source_ids = []
    with factory.begin() as session:
        investigation = Investigation(owner_scope=token, claim="synthetic", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", lease_token=token, lease_expires_at=datetime.now(timezone.utc) + timedelta(minutes=2), attempt=1))
        session.add(UploadedAsset(investigation_id=investigation_id, storage_key="image.png", sha256=digest, media_type="image/png", byte_size=image.stat().st_size))
        for owner in (token, "another-owner"):
            source = EvidenceSource(source_identity=uuid.uuid4().hex, source_url="https://example.test/" + uuid.uuid4().hex, title="synthetic image", content_hash=digest, visibility="private", owner_scope=owner)
            session.add(source); session.flush(); source_ids.append(source.id)
            evidence = EvidenceImage(source_id=source.id, storage_key="original/test", content_hash=digest, mime_type="image/png", width=4, height=4, caption="synthetic visible caption")
            session.add(evidence); session.flush()
            cache_or_link(session, provider, digest, "image", [0.0, 1.0] + [0.0] * 510, image_id=evidence.id)
    if origin_expired:
        import app.retrieval as retrieval
        real_retrieve=retrieval.retrieve_image_origins
        def expire_after_retrieval(session, **kwargs):
            hits=real_retrieve(session,**kwargs)
            session.get(Job, investigation_id).lease_expires_at=datetime.now(timezone.utc)-timedelta(seconds=1)
            return hits
        monkeypatch.setattr(retrieval,"retrieve_image_origins",expire_after_retrieval)
    try:
        report, error = DefaultRunner(factory, provider, str(tmp_path), use_image_query=True,
                                      context_report=context_report).run(investigation_id, token)
        if context_report and not origin_expired:
            assert error is None and report["verdict"] == "insufficient_evidence"
            assert len(report["evidence"])==1 and report["evidence"][0]["relationship"]=="context"
            assert any("independently of the claim" in item for item in report["limitations"])
        else:
            assert report is None and error["code"] == "pipeline_not_implemented"
        assert provider.image_inputs == [(0, 0, 255)]
        with factory() as session:
            artifact = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id, EvidenceArtifact.kind == "stored_retrieval")).scalar_one()
            ids = {candidate["source_id"] for candidate in artifact.payload["candidates"]}
            assert str(source_ids[0]) in ids and str(source_ids[1]) not in ids
            assert artifact.payload["candidates"][0]["score"] == pytest.approx(2 / 61)
            origin=session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id==investigation_id,
                EvidenceArtifact.kind=="image_origin_candidates")).scalar_one_or_none()
            if origin_expired:
                assert origin is None
            else:
                assert origin.payload["attempt"]==1 and origin.payload["revision"]==token
                assert [item["source_id"] for item in origin.payload["candidates"]]==[str(source_ids[0])]
                assert origin.payload["candidates"][0]["cosine_similarity"]==pytest.approx(1.0)
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
            session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(source_ids)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_worker_discovers_only_authorized_public_image_and_ingests_privately(tmp_path, monkeypatch):
    import app.discovery_service as service
    from app.evidence_storage import EvidenceStore
    from app.image_search_authorization import authorize_public_image, revoke_public_image
    from app.run_worker import build_public_image_discovery
    from app.safe_fetch import FetchedSource
    from app.web_discovery import DiscoveryLead, DiscoveryUnavailable

    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    image_url = "https://example.test/public.png"
    calls = []
    class Provider:
        identity = EmbeddingIdentity("worker-authorized-image", token, 512, "v1")
        def segment_text(self, text): return [text]
        def embed_texts(self, texts): return [[1.0] + [0.0] * 511 for _ in texts]
    class ImageSearch:
        def search_public_image(self, url, *, limit):
            calls.append((url, limit))
            return [DiscoveryLead("https://example.test/" + token, "Synthetic", "", "serpapi_lens")]
    def unavailable(*args): raise DiscoveryUnavailable("private detail")
    image = tmp_path / "image.png"; Image.new("RGB", (4, 4), "blue").save(image)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    with factory.begin() as session:
        investigation = Investigation(owner_scope=token, claim="synthetic evidence", timezone="UTC", status="queued")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="queued", attempt=0))
        session.add(UploadedAsset(investigation_id=investigation_id, storage_key="image.png", sha256=digest, media_type="image/png", byte_size=image.stat().st_size))
    store = EvidenceStore(str(tmp_path / "evidence"))
    original = service.discover_public_image_and_ingest
    def discover_with_synthetic_fetch(url, **kwargs):
        return original(url, **kwargs, fetch=lambda address: FetchedSource(address, "text/plain", b"synthetic evidence"))
    monkeypatch.setattr(service, "discover_public_image_and_ingest", discover_with_synthetic_fetch)
    callback = build_public_image_discovery(factory, store, ImageSearch())
    try:
        with factory.begin() as session:
            job = session.get(Job, investigation_id)
            job.state = "running"; job.lease_token = token; job.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=2)
        assert callback(token, investigation_id, token) is None and calls == []
        with factory.begin() as session:
            job = session.get(Job, investigation_id)
            job.state = "queued"; job.lease_token = None; job.lease_expires_at = None
        assert authorize_public_image(factory, investigation_id, token, image_url) == "created"
        with factory.begin() as session:
            job = session.get(Job, investigation_id)
            job.state = "running"; job.lease_token = token; job.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=2)
        assert callback("other-owner", investigation_id, token) is None and calls == []
        report, error = DefaultRunner(factory, Provider(), str(tmp_path), unavailable, store, image_discovery=callback).run(investigation_id, token)
        assert report is None and error["code"] == "pipeline_not_implemented"
        assert calls == [(image_url, 5)]
        with factory() as session:
            source = session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == token)).scalar_one()
            assert source.visibility == "private" and source.provenance["discovery_provider"] == "serpapi_lens"
            assert store.read(source.provenance["article_storage_key"]) == b"synthetic evidence"
            artifacts = {row.kind: row.payload for row in session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id)).scalars()}
            assert artifacts["web_discovery"] == {"status": "provider_unavailable"}
            assert artifacts["image_discovery"]["accepted"] == 1
            assert any(candidate["source_id"] == str(source.id) for candidate in artifacts["image_web_retrieval"]["candidates"])
            assert image_url not in str(artifacts)
        assert revoke_public_image(factory, investigation_id, token) == "revoked"
        assert callback(token, investigation_id, token) is None and len(calls) == 1
        with factory.begin() as session:
            session.get(Job, investigation_id).lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        assert callback(token, investigation_id, token) is None and len(calls) == 1
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
            session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == token))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


@pytest.mark.parametrize("state,attempt,seconds,expected", [("running", 3, -1, True), ("queued", 3, None, True), ("running", 3, 60, False), ("running", 2, -1, False)])
def test_exhausted_jobs_finish_only_after_lease_expires(state, attempt, seconds, expected):
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    expires = datetime.now(timezone.utc) + timedelta(seconds=seconds) if seconds is not None else None
    with factory.begin() as session:
        investigation = Investigation(owner_scope=owner, claim="synthetic", timezone="UTC", status=state)
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state=state, attempt=attempt, lease_token=owner if state == "running" else None, lease_expires_at=expires))
    try:
        with factory() as session:
            assert fail_exhausted_job(session, investigation_id=investigation_id) is expected
        with factory() as session:
            job, investigation = session.get(Job, investigation_id), session.get(Investigation, investigation_id)
            if expected:
                assert job.state == "finished" and job.lease_token is None
                assert investigation.status == "failed" and investigation.report is None
                assert investigation.error["code"] == "worker_attempts_exhausted"
            else:
                assert job.state == state and investigation.status == state
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))


def test_lease_renewal_rejects_wrong_expired_and_finished_jobs():
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    with factory.begin() as session:
        investigation = Investigation(owner_scope=token, claim="synthetic", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", lease_token=token, lease_expires_at=datetime.now(timezone.utc) + timedelta(seconds=10), attempt=1))
    try:
        with factory() as session:
            assert not renew_job_lease(session, investigation_id, "wrong")
            assert renew_job_lease(session, investigation_id, token, 120)
        with factory.begin() as session:
            job = session.get(Job, investigation_id)
            assert job.lease_expires_at > datetime.now(timezone.utc) + timedelta(seconds=60)
            job.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        with factory() as session:
            assert not renew_job_lease(session, investigation_id, token)
        with factory.begin() as session:
            job = session.get(Job, investigation_id)
            job.state = "finished"; job.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=1)
        with factory() as session:
            assert not renew_job_lease(session, investigation_id, token)
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))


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
        session.add(EvidencePassage(source_id=source.id, position=0, text="synthetic discovered evidence", content_hash=hashlib.sha256(b"synthetic discovered evidence").hexdigest(), chunking_version="test"))
    try:
        discovery = lambda *args: DiscoveryResult((source_id,), 0, 0)
        runner = DefaultRunner(factory, provider, str(tmp_path), discovery, EvidenceStore(str(tmp_path / "evidence")))
        report, error = runner.run(investigation_id, token)
        assert report is None and error["code"] == "pipeline_not_implemented"
        with factory() as session:
            artifact = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id, EvidenceArtifact.kind == "web_retrieval")).scalar_one()
            assert artifact.payload["candidates"][0]["source_id"] == str(source_id)
            outcome = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id, EvidenceArtifact.kind == "web_discovery")).scalar_one()
            assert outcome.payload == {"accepted": 1, "rejected": 0, "unchanged": 0, "budget_exhausted": False}
        empty_discovery = lambda *args: DiscoveryResult((), 2, 0)
        DefaultRunner(factory, provider, str(tmp_path), empty_discovery, EvidenceStore(str(tmp_path / "evidence"))).run(investigation_id, token)
        with factory() as session:
            outcomes = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id, EvidenceArtifact.kind == "web_discovery")).scalars().all()
            assert any(item.payload == {"accepted": 0, "rejected": 2, "unchanged": 0, "budget_exhausted": False} for item in outcomes)
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
            session.execute(delete(EvidenceSource).where(EvidenceSource.id == source_id))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_worker_records_provider_unavailable_without_sensitive_details(tmp_path):
    from app.web_discovery import DiscoveryUnavailable
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    class Provider:
        identity = EmbeddingIdentity("worker-test", token, 512, "v1")
        def segment_text(self, text): return [text]
        def embed_texts(self, texts): return [[1.0] + [0.0] * 511]
    image = tmp_path / "image.png"; Image.new("RGB", (4, 4), "blue").save(image)
    with factory.begin() as session:
        investigation = Investigation(owner_scope=token, claim="private synthetic claim", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", lease_token=token, lease_expires_at=datetime.now(timezone.utc) + timedelta(minutes=2), attempt=1))
        session.add(UploadedAsset(investigation_id=investigation_id, storage_key="image.png", sha256=hashlib.sha256(image.read_bytes()).hexdigest(), media_type="image/png", byte_size=image.stat().st_size))
    def fail(*args): raise DiscoveryUnavailable("sensitive provider detail")
    try:
        report, error = DefaultRunner(factory, Provider(), str(tmp_path), fail).run(investigation_id, token)
        assert report is None and error["code"] == "pipeline_not_implemented"
        with factory() as session:
            outcome = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id, EvidenceArtifact.kind == "web_discovery")).scalar_one()
            assert outcome.payload == {"status": "provider_unavailable"}
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))


def test_worker_discovers_ingests_and_retrieves_synthetic_source(tmp_path):
    from app.discovery_service import discover_and_ingest
    from app.evidence_storage import EvidenceStore
    from app.safe_fetch import FetchedSource
    from app.web_discovery import DiscoveryLead
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    class Provider:
        identity = EmbeddingIdentity("web-end-to-end", token, 512, "v1")
        def segment_text(self, text): return [text]
        def embed_texts(self, texts): return [[1.0] + [0.0] * 511 for _ in texts]
    class Search:
        def search(self, query, *, limit): return [DiscoveryLead("https://example.test/" + token, "Synthetic web source", "ignored snippet")]
    provider = Provider()
    store = EvidenceStore(str(tmp_path / "evidence"))
    image = tmp_path / "image.png"; Image.new("RGB", (4, 4), "blue").save(image)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    with factory.begin() as session:
        investigation = Investigation(owner_scope=token, claim="synthetic web evidence", timezone="UTC", status="running")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="running", lease_token=token, lease_expires_at=datetime.now(timezone.utc) + timedelta(minutes=2), attempt=1))
        session.add(UploadedAsset(investigation_id=investigation_id, storage_key="image.png", sha256=digest, media_type="image/png", byte_size=image.stat().st_size))
    def discovery(query, owner, investigation_id, lease_token):
        return discover_and_ingest(query, owner_scope=owner, search_provider=Search(), factory=factory, store=store, lease=(investigation_id, lease_token), fetch=lambda url: FetchedSource(url, "text/html", b"<p>synthetic web evidence</p>"))
    try:
        report, error = DefaultRunner(factory, provider, str(tmp_path), discovery, store).run(investigation_id, token)
        assert report is None and error["code"] == "pipeline_not_implemented"
        with factory() as session:
            source = session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == token)).scalar_one()
            assert source.visibility == "private"
            assert store.read(source.provenance["article_storage_key"]) == b"<p>synthetic web evidence</p>"
            artifact = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id, EvidenceArtifact.kind == "web_retrieval")).scalar_one()
            assert any(candidate["source_id"] == str(source.id) for candidate in artifact.payload["candidates"])
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
            session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == token))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))
