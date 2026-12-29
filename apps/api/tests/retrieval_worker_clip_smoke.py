"""Opt-in real CLIP, PostgreSQL and durable-worker retrieval smoke test."""
import hashlib
import contextlib
import io
import json
import os
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker

from app.embeddings import ClipProvider, embed_source
from app.evidence_storage import EvidenceStore
from app.models import EvidenceArtifact, EvidenceImage, EvidencePassage, EvidenceSource, Investigation, Job, UploadedAsset
from app.worker import DefaultRunner, finish_job


def main():
    factory = sessionmaker(bind=create_engine(os.environ["POSTGRES_TEST_DATABASE_URL"]), expire_on_commit=False)
    provider = ClipProvider(cache_folder=os.environ.get("CLIP_TEST_MODEL_CACHE"))
    token = uuid.uuid4().hex
    text = "A synthetic red square " + token
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        image = root / "upload.png"
        Image.new("RGB", (8, 8), (int(token[:2], 16), 0, 0)).save(image)
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        store = EvidenceStore(str(root / "evidence"))
        staged, image_hash, _ = store.stage(image)
        image_key = store.finalize(staged, image_hash)
        with factory.begin() as session:
            source = EvidenceSource(source_identity=token, source_url="https://example.test/" + token, title="Synthetic evidence", content_hash=digest, visibility="private", owner_scope=token)
            session.add(source); session.flush(); source_id = source.id
            session.add(EvidencePassage(source_id=source.id, position=0, text=text, content_hash=hashlib.sha256(text.encode()).hexdigest(), chunking_version="smoke"))
            evidence_image = EvidenceImage(source_id=source.id, storage_key=image_key, content_hash=image_hash, mime_type="image/png", width=8, height=8)
            session.add(evidence_image); session.flush(); evidence_image_id = evidence_image.id
        investigation_id = None
        try:
            embedding_result = embed_source(factory, provider, store, token, "private", token)
            with factory.begin() as session:
                investigation = Investigation(owner_scope=token, claim=text, timezone="UTC", status="running")
                session.add(investigation); session.flush(); investigation_id = investigation.id
                session.add(Job(investigation_id=investigation_id, state="running", attempt=1, lease_token=token, lease_expires_at=datetime.now(timezone.utc) + timedelta(minutes=2)))
                session.add(UploadedAsset(investigation_id=investigation_id, storage_key="upload.png", sha256=digest, media_type="image/png", byte_size=image.stat().st_size))
            report, error = DefaultRunner(factory, provider, str(root), use_image_query=True).run(investigation_id, token)
            with factory() as session:
                assert finish_job(session, investigation_id, token, report, error)
            with factory() as session:
                artifact = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id)).scalar_one()
                assert any(candidate["source_id"] == str(source_id) for candidate in artifact.payload["candidates"])
                matching_images = [candidate for candidate in artifact.payload["candidates"] if candidate["image_id"] == str(evidence_image_id)]
                assert len(matching_images) == 1 and matching_images[0]["score"] > 1 / 61
                investigation = session.get(Investigation, investigation_id)
                assert investigation.report is None and investigation.error["code"] == "pipeline_not_implemented"
                print(f"real CLIP worker smoke: created={embedding_result['created']}; source and image-query match found; candidates={len(artifact.payload['candidates'])}; status={investigation.status}; verdict=none")
            from app import retrieval_eval
            case_file = root / "synthetic-evaluation.json"
            case_file.write_text(json.dumps([{"query": text, "owner_scope": token, "expected_source_ids": [str(source_id)]}]), encoding="utf-8")
            original_provider = retrieval_eval.ClipProvider
            original_database_url = os.environ.get("DATABASE_URL")
            output = io.StringIO()
            try:
                retrieval_eval.ClipProvider = lambda cache_folder: provider
                os.environ["DATABASE_URL"] = os.environ["POSTGRES_TEST_DATABASE_URL"]
                with contextlib.redirect_stdout(output):
                    assert retrieval_eval.main(["--dataset", str(case_file), "--model-cache", os.environ.get("CLIP_TEST_MODEL_CACHE", ".")]) == 0
                metrics = json.loads(output.getvalue())
                assert metrics["cases"] == 1 and metrics["macro_recall_at_k"] == 1.0 and metrics["mrr_at_k"] == 1.0
                print("real CLIP synthetic evaluation smoke: cases=1; recall=1.0; mrr=1.0; not a quality benchmark")
                case_file.write_text(json.dumps([{"query": text, "owner_scope": token, "expected_source_ids": [str(source_id)], "image_path": "upload.png"}]), encoding="utf-8")
                multimodal_output = io.StringIO()
                with contextlib.redirect_stdout(multimodal_output):
                    assert retrieval_eval.main(["--dataset", str(case_file), "--model-cache", os.environ.get("CLIP_TEST_MODEL_CACHE", "."), "--image-root", str(root)]) == 0
                multimodal = json.loads(multimodal_output.getvalue())
                assert multimodal["query_mode"] == "multimodal" and multimodal["macro_recall_at_k"] == 1.0 and multimodal["mrr_at_k"] == 1.0
                print("real CLIP synthetic multimodal evaluation smoke: cases=1; recall=1.0; mrr=1.0; not a quality benchmark")
            finally:
                retrieval_eval.ClipProvider = original_provider
                if original_database_url is None:
                    os.environ.pop("DATABASE_URL", None)
                else:
                    os.environ["DATABASE_URL"] = original_database_url
        finally:
            with factory.begin() as session:
                if investigation_id is not None:
                    session.execute(delete(Investigation).where(Investigation.id == investigation_id))
                session.execute(delete(EvidenceSource).where(EvidenceSource.id == source_id))


if __name__ == "__main__":
    main()
