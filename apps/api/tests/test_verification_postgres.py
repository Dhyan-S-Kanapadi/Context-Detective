"""Exercise the public investigation API, real DB, and opt-in worker together."""
import hashlib
import io
import json
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import delete, select, text as sql_text

from app.db import session_factory
from app.embeddings import EmbeddingIdentity, cache_or_link
from app.main import Settings, create_app
from app.models import EmbeddingCache, EvidenceArtifact, EvidencePassage, EvidenceSource, Investigation, Job, UploadedAsset
from app.web_discovery import DiscoveryUnavailable
from app.worker import DefaultRunner, claim_job, finish_job
from test_contract import component_validator, load_contract
from test_local_nli import real_model  # optional session-scoped fixture


DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="PostgreSQL test URL required")


@pytest.mark.parametrize("proposal_mode", [None, "valid", "forged", "changed", "expired", "real"])
def test_api_worker_context_report_cites_only_current_visible_evidence(tmp_path, proposal_mode, request):
    local_model = request.getfixturevalue("real_model") if proposal_mode == "real" else None
    factory = session_factory(DATABASE_URL)
    nonce = uuid.uuid4().hex
    source_ids = []
    investigation_id = None

    class Provider:
        identity = EmbeddingIdentity("context-report-test", nonce, 512, "v1")
        def segment_text(self, text):
            return [text]
        def embed_texts(self, texts):
            return [[1.0] + [0.0] * 511 for _ in texts]

    def unavailable(*args):
        raise DiscoveryUnavailable("private provider error detail")

    provider = Provider()
    upload_dir = tmp_path / "uploads"
    settings = Settings("test", "127.0.0.1", 8000, DATABASE_URL, True, str(upload_dir))
    client = TestClient(create_app(settings))
    image = io.BytesIO()
    Image.new("RGB", (4, 4), "blue").save(image, format="PNG")
    claim = "synthetic event " + nonce
    try:
        response = client.post("/api/v1/investigations", data={"claim": claim, "timezone": "UTC"},
                               files={"image": ("test.png", image.getvalue(), "image/png")})
        assert response.status_code == 202, response.text
        investigation_id = uuid.UUID(response.json()["investigation_id"])

        with factory.begin() as session:
            for owner in ("local-development-user", "other-owner"):
                text = claim + " " + owner
                digest = hashlib.sha256(text.encode()).hexdigest()
                source = EvidenceSource(source_identity=uuid.uuid4().hex,
                                        source_url="https://example.test/" + uuid.uuid4().hex,
                                        title=owner, content_hash=digest, visibility="private",
                                        owner_scope=owner,
                                        publication_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
                session.add(source)
                session.flush()
                source_ids.append(source.id)
                passage = EvidencePassage(source_id=source.id, position=0, text=text,
                                          content_hash=digest, chunking_version="test")
                session.add(passage)
                session.flush()
                cache_or_link(session, provider, digest, "text", [1.0] + [0.0] * 511,
                              passage_id=passage.id, segment_index=0)
                if owner == "local-development-user":
                    visible_id = str(passage.id)
                else:
                    # Simulate stale internal records from a prior attempt;
                    # these must never enter the new report.
                    session.add(EvidenceArtifact(investigation_id=investigation_id,
                        kind="stored_retrieval", payload={"candidates": [
                            {"source_id": str(source.id), "passage_id": str(passage.id)}
                        ]}))

        with factory() as session:
            claimed = claim_job(session)
            assert claimed is not None and claimed[0] == investigation_id
        _, token, _ = claimed
        class ProposalProvider:
            def propose(self, request):
                assert request.claim == claim
                assert request.upload_sha256 == hashlib.sha256(image.getvalue()).hexdigest()
                assert [row.evidence_id for row in request.evidence] == [visible_id]
                # The provider must not run with the worker lease row locked.
                if proposal_mode in {"changed", "expired"}:
                    with factory.begin() as session:
                        session.execute(sql_text("SET LOCAL lock_timeout = '2s'"))
                        if proposal_mode == "changed":
                            session.get(EvidencePassage, uuid.UUID(visible_id)).text = "changed during assessment"
                        else:
                            session.get(Job, investigation_id).lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
                return json.dumps({"checks": [
                    {"aspect": "claim", "status": "supports", "citations": [{
                        "evidence_id": "forged" if proposal_mode == "forged" else visible_id,
                        "quote": claim, "relationship": "supports"}]},
                    {"aspect": "image", "status": "unknown", "citations": []},
                    {"aspect": "date", "status": "not_claimed", "citations": []},
                    {"aspect": "location", "status": "not_claimed", "citations": []},
                ]})

        runner = DefaultRunner(factory, provider, str(upload_dir),
                               discovery=unavailable, context_report=True,
                               verification_provider=local_model if local_model is not None else ProposalProvider() if proposal_mode else None)
        report, error = runner.run(investigation_id, token)
        with factory() as session:
            artifacts = session.execute(select(EvidenceArtifact).where(
                EvidenceArtifact.investigation_id == investigation_id,
                EvidenceArtifact.kind == "verification_proposal")).scalars().all()
            if proposal_mode == "expired":
                assert artifacts == []
                assert report is None
                assert finish_job(session, investigation_id, token, report, error) is False
                return
            elif proposal_mode is None:
                assert artifacts == []
            else:
                assert len(artifacts) == 1
                payload = artifacts[0].payload
                assert payload["attempt"] == claimed[2]
                assessment = payload["assessment"]
                assert assessment["public_verdict"] == "insufficient_evidence"
                if proposal_mode == "real":
                    assert assessment["status"] in {"inconclusive", "requires_review", "conflicting"}
                    assert payload["provider"]["model"] == "cross-encoder/nli-deberta-v3-xsmall"
                    assert payload["provider"]["pipeline_version"] == "local-nli-v1"
                elif proposal_mode == "valid":
                    assert assessment["status"] == "inconclusive"
                    citation = assessment["checks"][0]["citations"][0]
                    assert citation["evidence_id"] == visible_id
                elif proposal_mode == "forged":
                    assert assessment["reason"] == "unknown_evidence_id"
                else:
                    assert assessment["reason"] == "evidence_snapshot_changed"
                assert claim not in str(payload)
        assert error is None
        assert report["verdict"] == "insufficient_evidence"
        if proposal_mode == "changed":
            assert report["evidence"] == []
        else:
            assert [item["id"] for item in report["evidence"]] == [visible_id]
            assert report["evidence"][0]["published_at"] == "2026-01-01T00:00:00Z"
        assert "other-owner" not in str(report)
        assert "private provider error detail" not in str(report)
        assert any("unavailable" in value for value in report["limitations"])
        with factory() as session:
            assert finish_job(session, investigation_id, "wrong-token", report, None) is False
            assert finish_job(session, investigation_id, token, report, None)
        response = client.get(f"/api/v1/investigations/{investigation_id}")
        assert response.status_code == 200
        payload = response.json()
        assert (payload["status"], payload["stage"], payload["error"]) == ("completed", None, None)
        assert payload["report"] == report
        assert not list(component_validator(load_contract(), "Investigation").iter_errors(payload))
    finally:
        with factory.begin() as session:
            if investigation_id:
                session.execute(delete(Investigation).where(Investigation.id == investigation_id))
            if source_ids:
                session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(source_ids)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == nonce))


@pytest.mark.parametrize("report", [
    None,
    {"verdict": "supported", "summary": "Unsupported claim", "evidence": [], "limitations": []},
])
def test_finish_job_rejects_missing_and_decisive_unverified_reports(report):
    factory = session_factory(DATABASE_URL)
    with factory.begin() as session:
        investigation = Investigation(owner_scope=uuid.uuid4().hex, claim="synthetic", timezone="UTC")
        session.add(investigation)
        session.flush()
        investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id))
    try:
        with factory() as session:
            claimed = claim_job(session)
            assert claimed is not None and claimed[0] == investigation_id
            assert finish_job(session, investigation_id, claimed[1], report, None)
        with factory() as session:
            investigation = session.get(Investigation, investigation_id)
            assert investigation.status == "failed"
            assert investigation.error["code"] == "invalid_report"
            assert investigation.report is None
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))


def test_changed_uploaded_image_fails_before_inference_or_discovery(tmp_path):
    factory = session_factory(DATABASE_URL)
    nonce = uuid.uuid4().hex
    calls = []

    class Provider:
        identity = EmbeddingIdentity("must-not-run", nonce, 512, "v1")
        def segment_text(self, text):
            calls.append("embed")
            raise AssertionError("image integrity check must precede inference")

    image = tmp_path / "image.png"
    Image.new("RGB", (4, 4), "blue").save(image)
    original = image.read_bytes()
    with factory.begin() as session:
        investigation = Investigation(owner_scope=nonce, claim="claim", timezone="UTC")
        session.add(investigation)
        session.flush()
        investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id))
        session.add(UploadedAsset(investigation_id=investigation_id, storage_key="image.png",
                                  sha256=hashlib.sha256(original).hexdigest(),
                                  media_type="image/png", byte_size=len(original)))
    Image.new("RGB", (8, 8), "red").save(image)
    try:
        with factory() as session:
            claimed = claim_job(session)
            assert claimed is not None and claimed[0] == investigation_id
        runner = DefaultRunner(factory, Provider(), str(tmp_path),
                               discovery=lambda *args: calls.append("discovery"), context_report=True)
        report, error = runner.run(investigation_id, claimed[1])
        assert report is None and error["code"] == "image_integrity_failed"
        assert calls == []
        with factory() as session:
            assert finish_job(session, investigation_id, claimed[1], report, error)
        with factory() as session:
            stored = session.get(Investigation, investigation_id)
            assert stored.status == "failed" and stored.report is None
            assert stored.error["code"] == "image_integrity_failed"
            assert session.execute(select(EvidenceArtifact).where(
                EvidenceArtifact.investigation_id == investigation_id)).scalars().all() == []
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
