"""Private worker status must fail closed and never need a database login."""
import json
import os
import subprocess
import sys
import time

import pytest

from app.worker_health import (MAX_STATUS_BYTES, STATUS_ENV, WorkerStatus,
                               configured_path, is_ready, read_status)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity required")


@pytest.fixture
def status(tmp_path):
    return WorkerStatus(tmp_path/"worker-private"/"status.json")


@pytest.mark.parametrize("state,expected", [
    ("starting",False), ("idle",True), ("working",True), ("degraded",False),
    ("draining",False), ("failed",False), ("stopped",False),
])
def test_state_and_no_claim_metadata(status,state,expected):
    status.publish(state)
    data = read_status(status.path)
    assert set(data) == {"version", "pid", "start_ticks", "boot_id", "state", "monotonic_ns"}
    assert is_ready(status.path) is expected
    assert status.path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("state,seconds", [("working",46),("idle",91)])
def test_expired_readiness_budget(status,state,seconds):
    status.publish(state)
    data = read_status(status.path)
    data["monotonic_ns"] -= seconds*10**9
    status.path.write_text(json.dumps(data))
    assert not is_ready(status.path)


@pytest.mark.parametrize("field,value", [
    ("boot_id","foreign-boot"), ("start_ticks",-1), ("start_ticks",0),
    ("pid",2**31), ("pid",True), ("monotonic_ns",2**80),
    ("version",True), ("state",[]), ("version",2),
])
def test_wrong_identity_or_malformed_snapshot(status,field,value):
    status.publish("idle")
    data = read_status(status.path)
    data[field] = value
    status.path.write_text(json.dumps(data))
    assert not is_ready(status.path)


def test_missing_truncated_oversized_symlink_and_fifo(status,tmp_path):
    assert not is_ready(status.path)
    status.path.write_bytes(b'{"state"')
    assert not is_ready(status.path)
    status.path.write_bytes(b'x'*(MAX_STATUS_BYTES+1))
    assert not is_ready(status.path)
    status.publish("idle")
    duplicate = status.path.read_bytes().replace(b'"version":1', b'"version":1,"version":1')
    status.path.write_bytes(duplicate)
    assert not is_ready(status.path)
    status.publish("idle")
    alternate = tmp_path/"alternate.json"
    alternate.write_bytes(status.path.read_bytes())
    status.path.unlink()
    status.path.symlink_to(alternate)
    assert not is_ready(status.path)
    status.path.unlink()
    os.mkfifo(status.path)
    assert not is_ready(status.path)


def test_operator_config_and_probe_cli(status):
    assert configured_path({}) is None
    with pytest.raises(ValueError):
        configured_path({STATUS_ENV:"relative.json"})
    with pytest.raises(ValueError):
        configured_path({STATUS_ENV:""})
    env = os.environ.copy()
    env[STATUS_ENV] = str(status.path)
    env["DATABASE_URL"] = "not-a-real-database"
    for state, expected in (("working",0),("draining",1)):
        status.publish(state)
        result = subprocess.run([sys.executable,"-m","app.worker_health"],
                                env=env, capture_output=True, text=True, timeout=5)
        assert result.returncode == expected
        assert result.stdout.strip() == ("worker ready" if expected==0 else "worker not ready")
        assert result.stderr == ""


def test_failed_status_publication_invalidates_old_health(status,monkeypatch,caplog):
    status.publish("idle")
    def broken(*_):
        raise OSError("synthetic private path")
    monkeypatch.setattr(os,"replace",broken)
    status.record("working")
    assert not is_ready(status.path)
    assert "synthetic private path" not in caplog.text
    assert not list(status.path.parent.glob(".status-*"))
