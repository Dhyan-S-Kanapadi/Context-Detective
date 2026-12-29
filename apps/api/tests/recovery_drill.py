"""Synthetic, quiesced backup/restore drill; not a production backup tool.

Run only through scripts/validate_backend.py --recovery-drill. Both databases
and storage trees are created for this drill. No existing data is overwritten.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import func, select, text
from sqlalchemy.engine import make_url

from app.auth import REQUIRED_SCOPE
from app.db import session_factory
from app.embeddings import EmbeddingIdentity, embed_source
from app.evidence_storage import EvidenceStore
from app.ingestion import ingest_records, prepare_manifest
from app.main import Settings, create_app
from app.models import Base, Investigation, Job
from app.storage_audit import audit_root, reference_rows
from app.worker import DefaultRunner, claim_job, finish_job

PATH = "/api/v1/investigations"
CLAIM = "This is a synthetic recovery test of colored squares."
ISSUER = "https://recovery.example.invalid/issuer"
AUDIENCE = "https://recovery.example.invalid/api"


def require_disposable_pair(source, target, confirmed):
    a, b = make_url(source), make_url(target)
    if (not confirmed or a.database != "context_recovery_source"
            or b.database != "context_recovery_restored"
            or any(u.drivername != "postgresql+psycopg" or u.host != "127.0.0.1"
                   or not u.port or not u.username or not u.password or u.query for u in (a, b))
            or (a.host, a.port, a.username, a.password) != (b.host, b.port, b.username, b.password)):
        raise ValueError("a fresh, explicit disposable loopback recovery pair is required")
    return a, b


class SyntheticProvider:
    # Deliberately identical vectors for both owners; separation must be by
    # authorization, not an accidentally different model result.
    identity = EmbeddingIdentity("recovery-test-only", "v1", 512, "synthetic-v1")

    def segment_text(self, value):
        return [value]

    def embed_texts(self, texts):
        return [[1.0] + [0.0] * 511 for _ in texts]

    def embed_images(self, images):
        return self.embed_texts(images)


def make_png(color):
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(stream, format="PNG")
    return stream.getvalue()


def originals_digest(root):
    # All files here were produced by the synthetic fixture in private
    # directories. Do not recurse through links or special files.
    result = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("unexpected synthetic storage entry")
        if path.is_file():
            raw = path.read_bytes()
            result[str(path.relative_to(root))] = (len(raw), hashlib.sha256(raw).hexdigest())
    return result


def audit(factory, root):
    with factory() as session:
        session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
        return {
            "uploads": audit_root(root / "uploads", reference_rows(session, False, 10001)),
            "evidence": audit_root(root / "evidence", reference_rows(session, True, 10001), evidence=True),
        }


def assert_clean_audit(factory, root):
    result = audit(factory, root)
    assert not any(value["scan_incomplete"] or value["findings"] for value in result.values())
    assert result["uploads"]["counts"] == {"verified": 2}
    assert result["evidence"]["counts"] == {"verified": 4}


def process_one(factory, root, expected_id, expected_url):
    with factory() as session:
        claimed = claim_job(session)
    assert claimed and claimed[0] == expected_id and claimed[2] == 1
    _, token, _ = claimed
    runner = DefaultRunner(factory, SyntheticProvider(), str(root / "uploads"),
                           evidence_store=EvidenceStore(str(root / "evidence"), create=False),
                           context_report=True, use_image_query=True)
    report, error = runner.run(expected_id, token)
    assert error is None and report["verdict"] == "insufficient_evidence"
    assert {item["source_url"] for item in report["evidence"]} == {expected_url}
    with factory() as session:
        assert finish_job(session, expected_id, token, report, None)
    return report


def run(source_url, target_url, pg_bin, root, confirmed):
    if not __debug__:
        raise ValueError("drill requires assertions")
    source, target = require_disposable_pair(source_url, target_url, confirmed)
    root = Path(root).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    pg = Path(pg_bin).resolve(strict=True)
    source_root, restored_root, backup_root = (root / name for name in ("source", "restored", "backup"))
    source_root.mkdir(); restored_root.mkdir(); backup_root.mkdir()
    source_factory = session_factory(source_url)
    target_factory = session_factory(target_url)
    try:
        table_query = text("SELECT schemaname, tablename FROM pg_tables "
                           "WHERE schemaname NOT IN ('pg_catalog', 'information_schema') "
                           "AND schemaname NOT LIKE 'pg_%'")
        with source_factory() as session:
            assert set(session.execute(table_query)) == {
                ("public", table.name) for table in Base.metadata.sorted_tables
            } | {("public", "alembic_version")}
            assert all(not session.scalar(select(func.count()).select_from(table))
                       for table in Base.metadata.sorted_tables)
            version = session.scalar(text("SELECT version_num FROM alembic_version"))
            assert version
        with target_factory() as session:
            assert not list(session.execute(table_query))
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key())) | {"kid": "recovery"}
        public_key = root / "public-jwks.json"
        public_key.write_text(json.dumps({"keys": [jwk]}))

        def client(url, directory):
            settings = Settings("production", "127.0.0.1", 8000, url, False,
                                str(directory / "uploads"), ISSUER, AUDIENCE, str(public_key))
            return TestClient(create_app(settings))

        def headers(subject):
            now = int(time.time())
            claims = {"iss": ISSUER, "aud": AUDIENCE, "sub": subject, "iat": now,
                      "exp": now + 300, "jti": uuid.uuid4().hex, "client_id": "recovery",
                      "scope": REQUIRED_SCOPE}
            token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "recovery", "typ": "at+jwt"})
            return {"Authorization": "Bearer " + token, "Idempotency-Key": "recovery-key"}

        images = {"a": make_png("red"), "b": make_png("blue")}
        urls = {name: f"https://example.invalid/recovery-{name}" for name in images}
        ids = {}

        def upload(http, name):
            response = http.post(PATH, headers=headers(name), data={"claim": CLAIM},
                                 files={"image": ("synthetic.png", images[name], "image/png")})
            assert response.status_code == 202
            return uuid.UUID(response.json()["investigation_id"])

        def get(http, owner, investigation_id, expected=200):
            response = http.get(f"{PATH}/{investigation_id}", headers=headers(owner))
            assert response.status_code == expected
            return response.json()

        with client(source_url, source_root) as http:
            for name in images:
                ids[name] = upload(http, name)
        assert ids["a"] != ids["b"]
        store = EvidenceStore(str(source_root / "evidence"), create=True)
        for name, raw in images.items():
            imports = root / ("import-" + name)
            imports.mkdir()
            (imports / "image.png").write_bytes(raw)
            (imports / "article.txt").write_text(f"{CLAIM} Owner {name} synthetic article.")
            record = {"source_identity": "synthetic-recovery-" + name, "source_url": urls[name],
                      "title": "Synthetic owner " + name, "article_path": "article.txt",
                      "images": [{"path": "image.png", "caption": "Synthetic square"}],
                      "license_metadata": {"usage": "test-only"}}
            manifest = imports / "manifest.json"
            manifest.write_text(json.dumps({"schema_version": 1, "records": [record]}))
            with source_factory() as session:
                owner = session.get(Investigation, ids[name]).owner_scope
            prepared = prepare_manifest(manifest, imports, store)
            result = ingest_records(prepared, source_factory, store, imports, "private", owner)
            assert (result.created, result.failed, result.uncertain) == (1, 0, 0)
            assert embed_source(source_factory, SyntheticProvider(), store,
                                record["source_identity"], "private", owner)["failed"] == 0

        report_a = process_one(source_factory, source_root, ids["a"], urls["a"])
        with client(source_url, source_root) as http:
            saved_a = get(http, "a", ids["a"])
            assert saved_a["status"] == "completed" and saved_a["report"] == report_a
            saved_b = get(http, "b", ids["b"])
            assert saved_b["status"] == "queued"
        assert_clean_audit(source_factory, source_root)
        snapshot = originals_digest(source_root)
        assert len(snapshot) == 6
        # All writers have stopped. Close connection pools before the paired
        # snapshot; this is a quiesced logical dump + exact local copy.
        source_factory.kw["bind"].dispose()
        target_factory.kw["bind"].dispose()
        for name in ("uploads", "evidence"):
            shutil.copytree(source_root / name, backup_root / name)
        assert originals_digest(backup_root) == snapshot
        dump = backup_root / "database.dump"
        pg_env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH")
                  if k in os.environ} | {"PGPASSWORD": source.password}
        common = ["--host", source.host, "--port", str(source.port), "--username", source.username,
                  "--no-owner", "--no-privileges"]
        subprocess.run([str(pg / "pg_dump"), *common, "--dbname", source.database,
                        "--format=custom", "--file", str(dump)],
                       env=pg_env, timeout=90, check=True)
        subprocess.run([str(pg / "pg_restore"), *common, "--dbname", target.database,
                        "--exit-on-error", "--single-transaction", str(dump)],
                       env=pg_env, timeout=90, check=True)
        for name in ("uploads", "evidence"):
            shutil.copytree(backup_root / name, restored_root / name)
        assert originals_digest(restored_root) == snapshot
        with target_factory() as session:
            assert session.scalar(text("SELECT version_num FROM alembic_version")) == version
            assert session.get(Job, ids["a"]).state == "finished"
            assert session.get(Job, ids["b"]).state == "queued"
        assert_clean_audit(target_factory, restored_root)

        with client(target_url, restored_root) as http:
            assert http.get(f"{PATH}/{ids['a']}").status_code == 401
            get(http, "b", ids["a"], 404)
            get(http, "a", ids["b"], 404)
            assert get(http, "a", ids["a"]) == saved_a
            assert get(http, "b", ids["b"]) == saved_b
            assert all(upload(http, name) == ids[name] for name in images)
        assert originals_digest(restored_root) == snapshot
        report_b = process_one(target_factory, restored_root, ids["b"], urls["b"])
        with client(target_url, restored_root) as http:
            assert get(http, "b", ids["b"])["report"] == report_b
            assert get(http, "a", ids["a"]) == saved_a
        assert_clean_audit(target_factory, restored_root)
        # Inject exactly two defects into a NEW copy, not the good restore
        # (including a same-length corruption, proving SHA checks are used).
        mismatched = root / "mismatched"
        shutil.copytree(restored_root, mismatched)
        with target_factory() as session:
            upload_ref = next(reference_rows(session, False, 1))
            article_ref = next(row for row in reference_rows(session, True, 10001) if row.kind == "article")
        corrupted = mismatched / "uploads" / upload_ref.key
        raw = corrupted.read_bytes()
        corrupted.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        (mismatched / "evidence" / article_ref.key).unlink()
        negative = audit(target_factory, mismatched)
        assert negative["uploads"]["counts"] == {"verified": 1, "hash_mismatch": 1}
        assert negative["evidence"]["counts"] == {"verified": 3, "missing": 1}
        assert_clean_audit(target_factory, restored_root)
        assert originals_digest(restored_root) == snapshot
        return {"originals_verified": 6, "owner_isolation": True, "idempotent_replays": 2,
                "completed_report_preserved": True, "restored_queued_job_completed": True,
                "restored_citations_owner_scoped": True, "audit_detected_mismatch": True,
                "public_verdict": "insufficient_evidence", "schema_version": version,
                "model": "synthetic test vectors only", "scope": "quiesced local synthetic recovery"}
    finally:
        source_factory.kw["bind"].dispose()
        target_factory.kw["bind"].dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pg-bin", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--confirm-disposable", action="store_true")
    args = parser.parse_args()
    try:
        result = run(os.environ["DATABASE_URL"], os.environ["RECOVERY_RESTORE_DATABASE_URL"],
                     args.pg_bin, args.work_dir, args.confirm_disposable)
    except Exception as exc:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        print(f"Synthetic recovery drill failed: {type(exc).__name__} at {Path(frame.filename).name}:{frame.lineno}",
              file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
