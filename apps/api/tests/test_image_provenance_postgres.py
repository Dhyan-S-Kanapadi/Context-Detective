"""The worker must compare real original bytes, not image embedding scores."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import uuid

import pytest
from sqlalchemy import delete, select

from app.db import session_factory
from app.embeddings import EmbeddingIdentity, cache_or_link
from app.evidence_storage import EvidenceStore
from app.models import (
    EmbeddingCache, EvidenceArtifact, EvidenceImage, EvidenceSource,
    Investigation, Job, UploadedAsset,
)
from app.worker import DefaultRunner, claim_job, finish_job
from test_image_provenance import png, write_original

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="PostgreSQL test URL required")


@pytest.mark.parametrize("mode", ["no_provider", "valid_proposal", "tampered", "expired"])
def test_worker_provenance_scoped_actual_bytes(tmp_path, mode):
    factory = session_factory(DATABASE_URL)
    owner = uuid.uuid4().hex
    store = EvidenceStore(str(tmp_path / "evidence"))
    upload_bytes = png("blue")
    upload_path = tmp_path / "upload.png"
    upload_path.write_bytes(upload_bytes)
    digest = hashlib.sha256(upload_bytes).hexdigest()
    original_ids = {}
    storage_keys = {}
    source_ids = []

    class Embeddings:
        identity = EmbeddingIdentity("provenance-test", owner, 512, "v1")
        def segment_text(self, text):
            return [text]
        def embed_texts(self, texts):
            return [[1.0] + [0.0] * 511 for _ in texts]

    provider = Embeddings()
    with factory.begin() as session:
        investigation = Investigation(owner_scope=owner, claim="synthetic", timezone="UTC")
        session.add(investigation)
        session.flush()
        investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id))
        session.add(UploadedAsset(investigation_id=investigation_id, storage_key="upload.png",
                                  sha256=digest, byte_size=len(upload_bytes), media_type="image/png"))
        for name, data, source_owner, caption in [
            ("match", upload_bytes, owner, "A source image"),
            ("different", png("red"), owner, "Different original"),
            ("corrupt", upload_bytes, owner, "Corrupted original"),
            ("missing", upload_bytes, owner, "Missing original"),
            ("captionless", upload_bytes, owner, None),
            ("other_owner", upload_bytes, "other-owner", "Private image"),
        ]:
            key, recorded = write_original(store, data)
            source = EvidenceSource(source_identity=uuid.uuid4().hex,
                                    source_url="https://example.test/" + name,
                                    title=name, content_hash=recorded,
                                    visibility="private", owner_scope=source_owner)
            session.add(source)
            session.flush()
            source_ids.append(source.id)
            image = EvidenceImage(source_id=source.id, storage_key=key, content_hash=recorded,
                                  mime_type="image/png", width=3, height=3, caption=caption)
            session.add(image)
            session.flush()
            original_ids[name], storage_keys[name] = str(image.id), key
            cache_or_link(session, provider, recorded, "image", [1.0] + [0.0] * 511, image_id=image.id)
    (store.root / storage_keys["corrupt"]).write_bytes(png("green"))
    (store.root / storage_keys["missing"]).unlink()

    class ProposalProvider:
        def propose(self, request):
            actual = {record.evidence_id: record.image_integrity for record in request.evidence}
            assert actual[original_ids["match"]] == "same_bytes"
            assert original_ids["other_owner"] not in actual
            if mode == "tampered":
                (store.root / storage_keys["match"]).write_bytes(png("yellow"))
            elif mode == "expired":
                with factory.begin() as session:
                    session.get(Job, investigation_id).lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
            return json.dumps({"checks": [
                {"aspect": "claim", "status": "unknown", "citations": []},
                {"aspect": "image", "status": "supports", "citations": [{
                    "evidence_id": original_ids["match"], "quote": "A source image", "relationship": "supports"}]},
                {"aspect": "date", "status": "unknown", "citations": []},
                {"aspect": "location", "status": "unknown", "citations": []},
            ]})

    try:
        with factory() as session:
            claimed = claim_job(session)
            assert claimed and claimed[0] == investigation_id
        runner = DefaultRunner(factory, provider, str(tmp_path), evidence_store=store,
                               context_report=True,
                               verification_provider=None if mode == "no_provider" else ProposalProvider())
        report, error = runner.run(investigation_id, claimed[1])
        with factory() as session:
            artifacts = {row.kind: row.payload for row in session.execute(
                select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id)).scalars()}
            if mode == "expired":
                assert report is None and "image_provenance" not in artifacts
                assert "verification_proposal" not in artifacts
                assert not finish_job(session, investigation_id, claimed[1], report, error)
                return
            assert error is None and report["verdict"] == "insufficient_evidence"
            assert all(item["relationship"] == "context" for item in report["evidence"])
            observation = artifacts["image_provenance"]
            assert observation["attempt"] == claimed[2]
            assert {row["evidence_id"]: row["status"] for row in observation["observations"]} == {
                original_ids["match"]: "corrupt_bytes" if mode == "tampered" else "same_bytes",
                original_ids["different"]: "different_bytes",
                original_ids["corrupt"]: "corrupt_bytes",
                original_ids["missing"]: "unavailable",
                original_ids["captionless"]: "same_bytes",
            }
            assert not any(key in str(observation) for key in storage_keys.values())
            assert original_ids["other_owner"] not in str(report)
            assert original_ids["captionless"] not in {item["id"] for item in report["evidence"]}
            if mode == "no_provider":
                assert "verification_proposal" not in artifacts
            elif mode == "tampered":
                assert artifacts["verification_proposal"]["assessment"]["reason"] == "evidence_snapshot_changed"
            else:
                assessment = artifacts["verification_proposal"]["assessment"]
                assert assessment["status"] == "inconclusive"
                assert assessment["checks"][1]["citations"][0]["image_integrity"] == "same_bytes"
            assert finish_job(session, investigation_id, claimed[1], report, error)
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
            session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(source_ids)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == owner))
