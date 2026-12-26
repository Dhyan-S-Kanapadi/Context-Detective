import json
from uuid import uuid4

import pytest

from app import image_discovery_cli as cli
from app.discovery_service import DiscoveryResult
from app.evidence_repository import UncertainCommitError


ARGS = ["--public-image-url", "https://example.test/public.png", "--owner-scope", "owner", "--evidence-directory", "private-store"]


def test_confirmation_required_before_provider_access(monkeypatch):
    monkeypatch.setattr(cli, "SerpApiLens", lambda *_: pytest.fail("provider must not be created"))
    with pytest.raises(SystemExit):
        cli.main(ARGS)


def test_cli_reports_counts_without_secrets(monkeypatch, capsys):
    monkeypatch.setenv("SERPAPI_API_KEY", "secret-key")
    monkeypatch.setenv("DATABASE_URL", "secret-database-url")
    monkeypatch.setattr(cli, "SerpApiLens", lambda key: "provider")
    monkeypatch.setattr(cli, "session_factory", lambda url: "factory")
    monkeypatch.setattr(cli, "EvidenceStore", lambda root: "store")
    calls = []
    def discover(url, **kwargs):
        calls.append((url, kwargs))
        return DiscoveryResult((uuid4(),), 2, 0)
    monkeypatch.setattr(cli, "discover_public_image_and_ingest", discover)
    assert cli.main(ARGS + ["--confirm-external-request", "--limit", "2"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {"accepted": 1, "rejected": 2, "unchanged": 0, "budget_exhausted": False}
    assert "secret" not in output.out + output.err
    assert calls[0][1]["owner_scope"] == "owner" and calls[0][1]["limit"] == 2


def test_uncertain_commit_reports_safe_error(monkeypatch, capsys):
    monkeypatch.setenv("SERPAPI_API_KEY", "secret-key")
    monkeypatch.setenv("DATABASE_URL", "secret-database-url")
    monkeypatch.setattr(cli, "SerpApiLens", lambda key: None)
    monkeypatch.setattr(cli, "session_factory", lambda url: None)
    monkeypatch.setattr(cli, "EvidenceStore", lambda root: None)
    def fail(*args, **kwargs):
        raise UncertainCommitError("sensitive operation detail")
    monkeypatch.setattr(cli, "discover_public_image_and_ingest", fail)
    assert cli.main(ARGS + ["--confirm-external-request"]) == 1
    output = capsys.readouterr()
    assert "reconciliation" in output.err and "sensitive" not in output.err


def test_missing_configuration_stops_before_provider_access(monkeypatch, capsys):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(cli, "SerpApiLens", lambda *_: pytest.fail("provider must not be created"))
    assert cli.main(ARGS + ["--confirm-external-request"]) == 2
    assert "DATABASE_URL" in capsys.readouterr().err


def test_unexpected_failure_reports_possible_partial_import_without_details(monkeypatch, capsys):
    monkeypatch.setenv("SERPAPI_API_KEY", "secret-key")
    monkeypatch.setenv("DATABASE_URL", "secret-database-url")
    monkeypatch.setattr(cli, "SerpApiLens", lambda key: None)
    monkeypatch.setattr(cli, "session_factory", lambda url: None)
    monkeypatch.setattr(cli, "EvidenceStore", lambda root: None)
    def fail(*args, **kwargs):
        raise RuntimeError("private source text")
    monkeypatch.setattr(cli, "discover_public_image_and_ingest", fail)
    assert cli.main(ARGS + ["--confirm-external-request"]) == 1
    assert "earlier source imports may have completed" in capsys.readouterr().err
