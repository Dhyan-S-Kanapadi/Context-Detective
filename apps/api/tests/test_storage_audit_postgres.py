import json
import os
import uuid

import pytest
from sqlalchemy import delete

from app.db import session_factory
from app.models import EvidenceImage, EvidenceSource, Investigation, UploadedAsset
from app.storage_audit import main, reference_rows, valid_key
from test_storage_audit import ref

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="isolated PostgreSQL required")


def test_real_db_read_only_audit_upload_image_article(tmp_path, capsys):
    uploads, evidence = tmp_path/"uploads", tmp_path/"evidence"
    uploads.mkdir(); evidence.mkdir()
    up = ref(uploads, b"synthetic original")
    image = ref(evidence, b"synthetic image", evidence=True, kind="image")
    article = ref(evidence, b"private evidence text", evidence=True, kind="article")
    orphan = ref(evidence, b"unreferenced bytes", evidence=True, kind="image")
    owner = uuid.uuid4().hex
    factory = session_factory(DATABASE_URL)
    with factory() as session:
        existing_invalid = any(row.key is not None and not valid_key(row.key, True)
                               for row in reference_rows(session, True, 10001))
    with factory.begin() as session:
        investigation = Investigation(owner_scope=owner, claim="private claim", timezone="UTC")
        session.add(investigation); session.flush()
        investigation_id = investigation.id
        asset = UploadedAsset(investigation_id=investigation_id, storage_key=up.key,
                              sha256=up.digest, byte_size=up.size, media_type="image/png")
        source = EvidenceSource(source_url="https://example.test/private", title="private title",
                                owner_scope=owner, visibility="private", source_identity=owner,
                                content_hash=article.digest,
                                provenance={"article_storage_key":article.key, "article_sha256":article.digest,
                                            "private_metadata":"never output"})
        session.add_all([asset, source]); session.flush()
        source_id, asset_id = source.id, str(asset.id)
        visual = EvidenceImage(source_id=source_id, storage_key=image.key, content_hash=image.digest,
                               mime_type="image/png",width=1,height=1,caption="private caption")
        session.add(visual); session.flush(); visual_id = str(visual.id)
    (uploads/up.key).write_bytes(b"modified")
    (evidence/image.key).unlink()
    try:
        result = main(["--database-url",DATABASE_URL,"--upload-root",str(uploads),"--evidence-root",str(evidence)])
        assert result == 2
        output = capsys.readouterr().out
        assert all(private not in output for private in ("private claim","private evidence text","private title","private caption",owner,DATABASE_URL,str(tmp_path)))
        audit = json.loads(output)["roots"]
        assert any(item["record_id"] == asset_id and item["status"] == "size_mismatch"
                   for item in audit["uploads"]["findings"] if "record_id" in item)
        assert any(item["record_id"] == visual_id and item["status"] == "missing"
                   for item in audit["evidence"]["findings"] if "record_id" in item)
        assert audit["evidence"]["counts"]["verified"] >= 1
        # Some existing integration tests intentionally persist legacy storage
        # paths in this shared disposable test database. Those paths suppress
        # all orphan candidates rather than incorrectly aliasing a reference.
        assert audit["evidence"]["unreferenced_candidates_suppressed"] == existing_invalid
        if not existing_invalid:
            assert any(item.get("storage_key") == orphan.key and item["status"] == "unreferenced_candidate"
                       for item in audit["evidence"]["findings"])
        else:
            assert "unreferenced_candidate" not in audit["evidence"]["counts"]
        assert (evidence/orphan.key).exists() and (evidence/article.key).exists()
        with factory() as session:
            assert session.get(Investigation,investigation_id) is not None
            assert session.get(EvidenceSource,source_id) is not None
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id==investigation_id))
            session.execute(delete(EvidenceSource).where(EvidenceSource.id==source_id))
