"""Regression gate must never silently accept skipped integration tests."""
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

spec = importlib.util.spec_from_file_location(
    "validate_backend", Path(__file__).resolve().parents[3] / "scripts/validate_backend.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def report(tmp_path, change=None):
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite")
    passed = ET.SubElement(suite, "testcase", classname="tests.test_api", name="test_example")
    for (module, name), reason in validation.MODEL_SKIPS.items():
        case = ET.SubElement(suite, "testcase", classname=module, name=name)
        ET.SubElement(case, "skipped", type="pytest.skip", message=reason)
    if change:
        change(suite, passed)
    path = tmp_path / "results.xml"
    ET.ElementTree(root).write(path)
    return path


def test_expected_model_skips_are_explicit(tmp_path):
    assert validation.check_regression_report(report(tmp_path)) == {"passed": 1, "model_skipped": 4}


@pytest.mark.parametrize("change", [
    lambda suite, passed: ET.SubElement(passed, "skipped", type="pytest.skip", message="isolated PostgreSQL required"),
    lambda suite, passed: ET.SubElement(passed, "failure"),
    lambda suite, passed: ET.SubElement(passed, "error"),
    lambda suite, passed: suite.remove(passed),
    lambda suite, passed: suite.remove(suite[-1]),
    lambda suite, passed: suite[-1][0].set("type", "pytest.xfail"),
    lambda suite, passed: suite[-1][0].set("message", "PostgreSQL test URL required"),
])
def test_reject_incomplete_regression(tmp_path, change):
    with pytest.raises(ValueError):
        validation.check_regression_report(report(tmp_path, change))


def test_validation_environment_does_not_inherit_credentials_or_pytest_flags(monkeypatch):
    for key in ("DATABASE_URL", "POSTGRES_TEST_DATABASE_URL", "PGHOST", "TAVILY_API_KEY",
                "SERPAPI_API_KEY", "NLI_TEST_MODEL_DIRECTORY", "PYTEST_ADDOPTS",
                "CONTEXT_DETECTIVE_LOCAL_AUTH_ENABLED", "COMPOSE_FILE"):
        monkeypatch.setenv(key, "must-not-leak")
        assert key not in validation.clean_environment()


def test_rendered_compose_gate_rejects_unsafe_changes():
    from copy import deepcopy
    worker = {
        "healthcheck": {"test": ["CMD", "python", "-m", "app.worker_health"]},
        "stop_grace_period": "2m0s",
        "environment": {"CONTEXT_DETECTIVE_WORKER_STATUS_FILE": "/tmp/context-detective-worker/status.json"},
    }
    base = {"services": {"worker": worker, **{
        name: {"ports": [{"host_ip": "127.0.0.1"}]} for name in ("db", "api")}}}
    evidence = deepcopy(base)
    evidence["networks"] = {"evidence_private": {"internal": True}}
    offline = evidence["services"]["worker"]
    offline["networks"] = {"evidence_private": None}
    offline["volumes"] = [{"type": "bind", "target": "/app/models", "read_only": True}]
    offline["environment"].update(CONTEXT_DETECTIVE_OFFLINE_EVIDENCE_ENABLED="true",
                                  CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED="false",
                                  CONTEXT_DETECTIVE_IMAGE_DISCOVERY_ENABLED="false",
                                  ORT_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_TELEMETRY="1")
    validation.check_compose(base, evidence)
    for key, value in (("stop_grace_period", "3s"), ("ports", [{"host_ip": "0.0.0.0"}]),
                       ("networks", {"default": None}), ("healthcheck", {"test": ["CMD", "true"]})):
        changed = deepcopy(evidence)
        changed["services"]["worker"][key] = value
        with pytest.raises(ValueError):
            validation.check_compose(base, changed)
    for key in ("ORT_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY"):
        changed = deepcopy(evidence)
        changed["services"]["worker"]["environment"][key] = "0"
        with pytest.raises(ValueError):
            validation.check_compose(base, changed)
    changed = deepcopy(base)
    changed["services"]["api"]["ports"][0]["host_ip"] = "0.0.0.0"
    with pytest.raises(ValueError):
        validation.check_compose(changed, evidence)


def test_structured_process_stdout_is_not_corrupted_by_stderr(tmp_path):
    import json
    import os
    import sys
    validation.run_logged_command(
        [sys.executable, "-c", 'import sys; print("warning", file=sys.stderr); print("{\\"ok\\": true}")'],
        "result", output=tmp_path, cwd=tmp_path, env=dict(os.environ), json_stdout=True)
    assert json.loads((tmp_path / "result.log").read_text()) == {"ok": True}
    assert (tmp_path / "result.stderr.log").read_text().strip() == "warning"


def test_structured_process_nonzero_exit_is_not_accepted(tmp_path):
    import os
    import sys
    with pytest.raises(RuntimeError, match="failed"):
        validation.run_logged_command(
            [sys.executable, "-c", 'print("{}"); raise SystemExit(3)'],
            "failed", output=tmp_path, cwd=tmp_path, env=dict(os.environ), json_stdout=True)
