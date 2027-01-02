"""Real PostgreSQL uniqueness races and commit/rollback failure boundaries."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
import threading
import uuid

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

import app.main as api
from app.db import session_factory
from app.models import IdempotencyRecord, Investigation, Job, UploadedAsset

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="isolated PostgreSQL required")


@pytest.fixture
def context(tmp_path):
    nonce = uuid.uuid4().hex
    factory = session_factory(DATABASE_URL)
    directory = tmp_path / "uploads"
    app = api.create_app(api.Settings("test", "127.0.0.1", 8000, DATABASE_URL, True, str(directory)))
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(stream, format="PNG")
    raw = stream.getvalue()

    def post(claim=None, key=nonce):
        headers = {} if key is None else {"Idempotency-Key": key}
        with TestClient(app) as client:
            return client.post("/api/v1/investigations", headers=headers,
                               data={"claim": claim or nonce},
                               files={"image": ("test.png", raw, "image/png")})

    def records(expected_count):
        with factory() as session:
            investigations = session.scalars(select(Investigation).where(Investigation.claim.startswith(nonce))).all()
            assert len(investigations) == expected_count
            ids = [item.id for item in investigations]
            assets = session.scalars(select(UploadedAsset).where(UploadedAsset.investigation_id.in_(ids))).all()
            jobs = session.scalars(select(Job).where(Job.investigation_id.in_(ids))).all()
            assert len(assets) == len(jobs) == expected_count
            for asset in assets:
                assert (directory / asset.storage_key).read_bytes() == raw
                assert asset.sha256 == hashlib.sha256(raw).hexdigest()
            return ids

    try:
        yield nonce, factory, directory, post, records
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.claim.startswith(nonce)))


@pytest.mark.parametrize("different_claim", [False, True])
def test_concurrent_same_key_resolves_actual_unique_constraint(context, monkeypatch, different_claim):
    nonce, factory, directory, post, records = context
    original = api._lookup_idempotency
    barrier = threading.Barrier(2)

    def simultaneous_lookup(session, owner, key):
        result = original(session, owner, key)
        if result is None:
            barrier.wait(timeout=10)
        return result
    monkeypatch.setattr(api, "_lookup_idempotency", simultaneous_lookup)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(post, nonce)
        second = executor.submit(post, nonce+"-different" if different_claim else nonce)
        responses = [first.result(timeout=20), second.result(timeout=20)]
    assert sorted(r.status_code for r in responses) == ([202, 409] if different_claim else [202, 202])
    ids = records(1)
    for response in responses:
        if response.status_code == 202:
            assert response.json()["investigation_id"] == str(ids[0])
        else:
            assert response.json()["error"]["code"] == "idempotency_conflict"
    assert len(list((directory / "original").iterdir())) == 1
    with factory() as session:
        assert session.scalar(select(IdempotencyRecord).where(IdempotencyRecord.key == nonce)).investigation_id == ids[0]


def test_lost_commit_ack_preserves_original_and_retry_replays(context, monkeypatch):
    nonce, factory, directory, post, records = context
    class LostAckSession(Session):
        def commit(self):
            super().commit()
            raise OSError("simulated lost commit acknowledgement")
    injected = sessionmaker(bind=factory.kw["bind"], class_=LostAckSession, expire_on_commit=False)
    monkeypatch.setattr(api, "session_factory", lambda _: injected)
    assert post().status_code == 503
    ids = records(1)
    assert len(list((directory / "original").iterdir())) == 1
    retry = post()
    assert retry.status_code == 202 and retry.json()["investigation_id"] == str(ids[0])
    records(1)
    assert len(list((directory / "original").iterdir())) == 1


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_before_commit_failure_only_cleans_after_confirmed_rollback(context, monkeypatch, rollback_fails):
    nonce, factory, directory, post, records = context
    class FailingSession(Session):
        def flush(self, objects=None):
            raise RuntimeError("simulated flush failure")
        def rollback(self):
            super().rollback()
            if rollback_fails:
                raise OSError("simulated rollback acknowledgement failure")
    injected = sessionmaker(bind=factory.kw["bind"], class_=FailingSession, expire_on_commit=False)
    monkeypatch.setattr(api, "session_factory", lambda _: injected)
    assert post().status_code == 503
    records(0)
    assert len(list((directory / "original").iterdir())) == (1 if rollback_fails else 0)


@pytest.mark.parametrize("key", ["", " " * 4, "x"*256])
def test_invalid_idempotency_key_rejected_before_storage(context, key):
    nonce, factory, directory, post, records = context
    response = post(key=key)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_idempotency_key"
    records(0)
    assert not directory.exists()


def test_oversized_image_rejected_before_original_or_investigation(context):
    nonce, factory, directory, _, records = context
    from test_upload_pixels import large_header_png
    app = api.create_app(api.Settings("test", "127.0.0.1", 8000, DATABASE_URL, True, str(directory)))
    with TestClient(app) as client:
        with pytest.warns(Image.DecompressionBombWarning):
            response = client.post("/api/v1/investigations", data={"claim":nonce},
                                   files={"image":("large.png",large_header_png(8000,6000),"image/png")})
    assert response.status_code == 413
    records(0)
    assert not list(directory.iterdir())


def test_envelope_overflow_rejected_with_real_database(context):
    nonce, factory, directory, _, records = context
    from app.request_limits import MAX_INVESTIGATION_BODY_BYTES
    app = api.create_app(api.Settings("test", "127.0.0.1", 8000, DATABASE_URL, True, str(directory)))
    with TestClient(app) as client:
        response = client.post("/api/v1/investigations", data={"claim": nonce},
                               files={"image": ("too-large.png", b"x" * MAX_INVESTIGATION_BODY_BYTES, "image/png")})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    records(0)
    assert not directory.exists()


def test_max_legal_image_bytes_with_unicode_claim_persist(context):
    nonce, factory, directory, _, _records = context
    from app.storage import MAX_UPLOAD_BYTES
    stream = io.BytesIO()
    Image.new("RGB", (1, 1), "blue").save(stream, format="PNG")
    # A valid PNG followed by padding, used solely to reach the exact file byte limit.
    raw = stream.getvalue() + b"\0" * (MAX_UPLOAD_BYTES - len(stream.getvalue()))
    assert len(raw) == MAX_UPLOAD_BYTES
    app = api.create_app(api.Settings("test", "127.0.0.1", 8000, DATABASE_URL, True, str(directory)))
    with TestClient(app) as client:
        response = client.post("/api/v1/investigations", data={"claim": nonce + "界"*(2000-len(nonce)), "timezone": "UTC"},
                               files={"image": ("max.png", raw, "image/png")})
    assert response.status_code == 202
    with factory() as session:
        inv = session.scalar(select(Investigation).where(Investigation.claim.startswith(nonce)))
        assert inv is not None
        asset = session.scalar(select(UploadedAsset).where(UploadedAsset.investigation_id == inv.id))
        job = session.scalar(select(Job).where(Job.investigation_id == inv.id))
        assert asset is not None and job is not None
        assert (directory / asset.storage_key).read_bytes() == raw
        assert asset.sha256 == hashlib.sha256(raw).hexdigest()
