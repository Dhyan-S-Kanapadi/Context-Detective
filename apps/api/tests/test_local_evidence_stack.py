"""Guard the opt-in development wiring without requiring Docker for pytest."""
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import yaml

from app.run_worker import validate_worker_configuration

ROOT = Path(__file__).resolve().parents[3]


def test_offline_compose_does_not_change_default_worker_or_public_ports():
    base = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    override = yaml.safe_load((ROOT / "compose.evidence.yaml").read_text(encoding="utf-8"))
    assert set(override["services"]) == {"db", "worker"}
    original = base["services"]["worker"]
    offline = override["services"]["worker"]
    assert "CONTEXT_DETECTIVE_OFFLINE_EVIDENCE_ENABLED" not in original["environment"]
    assert original["stop_grace_period"] == "120s"
    assert original["healthcheck"]["test"] == ["CMD", "python", "-m", "app.worker_health"]
    assert original["environment"]["CONTEXT_DETECTIVE_WORKER_STATUS_FILE"] == "/tmp/context-detective-worker/status.json"
    assert "healthcheck" not in offline  # inherited from base
    assert "stop_grace_period" not in offline  # inherited from base
    assert override["networks"]["evidence_private"]["internal"] is True
    assert offline["networks"] == ["evidence_private"]
    assert set(override["services"]["db"]["networks"]) == {"default", "evidence_private"}
    assert base["services"]["api"]["ports"] == ["127.0.0.1:8000:8000"]
    assert base["services"]["db"]["ports"] == ["127.0.0.1:5432:5432"]
    assert "ports" not in offline
    assert "context_detective_uploads:/app/runtime/uploads" in original["volumes"]
    assert "context_detective_uploads:/app/runtime/uploads" in base["services"]["api"]["volumes"]
    bindings = [x for x in offline["volumes"] if isinstance(x, dict)]
    assert bindings == [{"type": "bind", "source": "./models", "target": "/app/models",
                         "read_only": True, "bind": {"create_host_path": False}}]
    assert offline["build"]["dockerfile"] == "Dockerfile.evidence"
    assert not any(key in offline["environment"] for key in ("TAVILY_API_KEY", "SERPAPI_API_KEY"))
    validate_worker_configuration(original["environment"] | offline["environment"])


def test_synthetic_demo_is_new_local_data_without_overwrites(tmp_path):
    destination = tmp_path / "demo"
    cmd = [sys.executable, str(ROOT / "scripts/create_local_demo.py"), str(destination)]
    first = subprocess.run(cmd, capture_output=True)
    assert first.returncode == 0
    with Image.open(destination / "image.png") as image:
        assert image.format == "PNG" and image.size == (64, 64)
        assert image.getpixel((0, 0)) == (255, 0, 0)
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["records"][0]["license_metadata"]["usage"] == "test-only"
    original = (destination / "article.txt").read_bytes()
    assert b"synthetic test-only" in original
    second = subprocess.run(cmd, capture_output=True)
    assert second.returncode != 0
    assert (destination / "article.txt").read_bytes() == original
