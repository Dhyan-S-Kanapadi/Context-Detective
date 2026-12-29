"""Service-pool bounds and safe API failure behavior with real PostgreSQL."""
import io
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, TimeoutError as PoolTimeout

import app.main as api
from app.db import RuntimeDbLimits, runtime_session_factory

PATH = "/api/v1/investigations"
UNAVAILABLE = {"error": {"code": "persistence_unavailable",
                         "message": "investigation data is temporarily unavailable"}}


def settings(tmp_path, url):
    return api.Settings("test", "127.0.0.1", 8000, url, True, str(tmp_path/"uploads"))


@pytest.mark.parametrize("kwargs", [
    {"pool_size":0}, {"pool_timeout_seconds":0}, {"pool_timeout_seconds":float("nan")},
    {"connect_timeout_seconds":1}, {"statement_timeout_ms":0}, {"lock_timeout_ms":0},
    {"statement_timeout_ms":100, "lock_timeout_ms":200},
])
def test_invalid_runtime_limits_rejected(kwargs):
    with pytest.raises(ValueError):
        RuntimeDbLimits(**kwargs)


def test_missing_database_safe_503_without_affecting_health(tmp_path):
    with TestClient(api.create_app(settings(tmp_path, ""))) as client:
        assert client.get("/health").json() == {"status":"ok"}
        response = client.get(PATH)
        assert response.status_code == 503 and response.json() == UNAVAILABLE


def test_refused_database_safe_api_error(tmp_path, caplog):
    # Hold an unused loopback port bound but not listening so no other
    # service can accept the synthetic connection.
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
        url = f"postgresql+psycopg://synthetic:dummy-private@127.0.0.1:{port}/synthetic"
        with TestClient(api.create_app(settings(tmp_path, url))) as client:
            for path in (PATH, PATH+"/"+str(uuid.uuid4())):
                response = client.get(path)
                assert response.status_code == 503 and response.json() == UNAVAILABLE
            assert client.get("/health").status_code == 200
        env = {k:v for k,v in os.environ.items() if not k.startswith("CONTEXT_DETECTIVE_")}
        env["DATABASE_URL"] = url
        worker = subprocess.run([sys.executable, "-m", "app.run_worker"], env=env,
                                capture_output=True, text=True, timeout=10)
        assert worker.returncode == 1
        assert "Worker database operation failed; restart required" in worker.stderr
        assert "dummy-private" not in worker.stderr and "Traceback" not in worker.stderr
    assert "dummy-private" not in caplog.text


def test_stalled_loopback_handshake_has_connect_timeout():
    with socket.socket() as unresponsive:
        unresponsive.bind(("127.0.0.1", 0))
        unresponsive.listen(1)
        port = unresponsive.getsockname()[1]
        factory = runtime_session_factory(
            f"postgresql+psycopg://synthetic@127.0.0.1:{port}/synthetic",
            limits=RuntimeDbLimits(connect_timeout_seconds=2))
        try:
            began = time.monotonic()
            with factory() as session, pytest.raises(DBAPIError):
                session.scalar(text("SELECT 1"))
            assert time.monotonic()-began < 6
        finally:
            factory.kw["bind"].dispose()


@pytest.fixture
def runtime():
    url = os.getenv("POSTGRES_TEST_DATABASE_URL")
    if not url:
        pytest.skip("isolated PostgreSQL required")
    limits = RuntimeDbLimits(pool_size=2, pool_timeout_seconds=.8,
                             statement_timeout_ms=600, lock_timeout_ms=250)
    factory = runtime_session_factory(url, limits=limits)
    try:
        yield url, factory
    finally:
        factory.kw["bind"].dispose()


def test_actual_postgres_timeouts_and_pool_reuse(runtime):
    _, factory = runtime
    key = uuid.uuid4().int % (2**63-1)
    with factory() as owner, factory() as waiter:
        assert owner.scalar(text("SHOW statement_timeout")) == "600ms"
        assert owner.scalar(text("SHOW lock_timeout")) == "250ms"
        owner.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key":key})
        began = time.monotonic()
        with pytest.raises(DBAPIError) as locked:
            waiter.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key":key})
        assert locked.value.orig.sqlstate == "55P03"
        assert time.monotonic()-began < 3
        waiter.rollback()
        with pytest.raises(DBAPIError) as timed_out:
            waiter.execute(text("SELECT pg_sleep(2)"))
        assert timed_out.value.orig.sqlstate == "57014"
        waiter.rollback()
        assert waiter.scalar(text("SELECT 1")) == 1
        with factory() as third:
            began = time.monotonic()
            with pytest.raises(PoolTimeout):
                third.scalar(text("SELECT 1"))
            assert time.monotonic()-began < 3
        owner.rollback()
    with factory() as checked_in:
        assert checked_in.scalar(text("SELECT 1")) == 1


def test_api_lazy_shared_pool_and_disposal(runtime, tmp_path, monkeypatch):
    url, factory = runtime
    calls = []
    engine = factory.kw["bind"]
    old_pool = engine.pool

    def create_factory(database_url):
        calls.append(database_url)
        return factory

    monkeypatch.setattr(api, "session_factory", create_factory)
    app = api.create_app(settings(tmp_path, url))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert calls == []
        for _ in range(4):
            assert client.get(PATH).status_code == 200
        assert calls == [url]
        assert engine.pool is old_pool and old_pool.checkedin() == 1
    assert engine.pool is not old_pool and old_pool.checkedin() == 0


def test_pool_saturation_returns_safe_503_without_blocking_liveness(runtime, tmp_path, monkeypatch):
    url, factory = runtime
    # The actual engine's two connections are held by this test.
    monkeypatch.setattr(api, "session_factory", lambda _: factory)
    reached_lookup = threading.Event()
    original_lookup = api._lookup_idempotency
    def observed_lookup(*args):
        reached_lookup.set()
        return original_lookup(*args)
    monkeypatch.setattr(api, "_lookup_idempotency", observed_lookup)
    original = io.BytesIO()
    Image.new("RGB",(8,8),"blue").save(original,"PNG")
    raw = original.getvalue()
    with TestClient(api.create_app(settings(tmp_path,url))) as client:
        with factory() as first, factory() as second:
            first.scalar(text("SELECT 1"))
            second.scalar(text("SELECT 1"))
            assert client.get(PATH).json() == UNAVAILABLE
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = executor.submit(client.post, PATH,
                    headers={"Idempotency-Key":uuid.uuid4().hex},
                    data={"claim":"synthetic pool saturation"},
                    files={"image":("test.png",raw,"image/png")})
                assert reached_lookup.wait(4)
                assert client.get("/health").json() == {"status":"ok"}
                assert not pending.done(), "DB checkout blocked the ASGI event loop"
                response = pending.result(timeout=4)
                assert response.status_code == 503
                assert response.json()["error"]["code"] == "persistence_unavailable"
        assert client.get(PATH).status_code == 200
    assert not list((tmp_path/"uploads"/"original").iterdir())
