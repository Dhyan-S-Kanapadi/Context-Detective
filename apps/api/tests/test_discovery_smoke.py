import json

import pytest

from app import discovery_smoke
from app.web_discovery import DiscoveryUnavailable


def test_smoke_requires_explicit_confirmation(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(SystemExit): discovery_smoke.main(["tavily"])


def test_smoke_missing_credentials_does_not_call_provider(monkeypatch, capsys):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert discovery_smoke.main(["tavily", "--confirm-external-request"]) == 2
    assert "TAVILY_API_KEY is not configured" in capsys.readouterr().err


def test_tavily_smoke_reports_count_without_returning_content(monkeypatch, capsys):
    monkeypatch.setenv("TAVILY_API_KEY", "secret-key")
    class Provider:
        def __init__(self, key): assert key == "secret-key"
        def search(self, query, *, limit):
            assert limit == 1 and query == "synthetic red square geometric shape"
            return [object()]
    monkeypatch.setattr(discovery_smoke, "TavilySearch", Provider)
    assert discovery_smoke.main(["tavily", "--confirm-external-request"]) == 0
    output = capsys.readouterr().out
    assert "secret-key" not in output
    assert json.loads(output) == {"provider": "tavily", "request_completed": True, "valid_leads": 1}


def test_smoke_reports_safe_provider_failure(monkeypatch, capsys):
    monkeypatch.setenv("SERPAPI_API_KEY", "secret-key")
    class Provider:
        def __init__(self, key): pass
        def search_public_image(self, url, *, limit): raise DiscoveryUnavailable("image discovery provider unavailable")
    monkeypatch.setattr(discovery_smoke, "SerpApiLens", Provider)
    assert discovery_smoke.main(["serpapi", "--public-image-url", "https://example.test/synthetic.png", "--confirm-external-request"]) == 1
    assert "secret-key" not in capsys.readouterr().err
