import io
import json

import pytest

from app.web_discovery import DiscoveryUnavailable, TavilySearch


def test_search_sends_bounded_request_and_returns_untrusted_leads():
    requests = []
    def opener(request, timeout):
        requests.append((request, timeout))
        return io.BytesIO(json.dumps({"results": [{"url": "https://example.test/a", "title": "Title", "content": "Snippet"}, {"url": "file:///secret", "title": "bad", "content": "x"}]}).encode())
    leads = TavilySearch("test-key", opener=opener).search("original claim", limit=2)
    assert len(leads) == 1 and leads[0].url == "https://example.test/a"
    assert json.loads(requests[0][0].data)["query"] == "original claim"
    assert requests[0][1] == 10


def test_search_rejects_invalid_input_and_hides_provider_errors():
    def opener(*args, **kwargs):
        raise RuntimeError("secret provider detail")
    provider = TavilySearch("test-key", opener=opener)
    with pytest.raises(ValueError): provider.search("", limit=5)
    with pytest.raises(DiscoveryUnavailable, match="provider unavailable") as exc:
        provider.search("claim")
    assert "secret" not in str(exc.value)


def test_search_skips_malformed_urls_without_crashing():
    def opener(request, timeout):
        return io.BytesIO(json.dumps({"results": [{"url": "https://[invalid", "title": "bad"}, {"url": "https://example.test:bad/", "title": "bad port"}, {"url": "https://example.test/good", "title": "good"}]}).encode())
    leads = TavilySearch("test-key", opener=opener).search("claim", limit=3)
    assert [lead.url for lead in leads] == ["https://example.test/good"]


def test_search_fills_limit_after_invalid_and_duplicate_results():
    results = [
        {"url": "http://example.test/insecure", "title": "insecure"},
        {"url": "https://example.test:80/wrong", "title": "wrong port"},
        {"url": "https://example.test/space here", "title": "space"},
        {"url": "https://example.test:invalid/", "title": "bad"},
        {"url": "https://example.test/good", "title": "good"},
        {"url": "https://example.test/good", "title": "duplicate"},
        {"url": "https://example.test/second", "title": "second"},
    ]
    provider = TavilySearch("test-key", opener=lambda *args, **kwargs: io.BytesIO(json.dumps({"results": results}).encode()))
    leads = provider.search("claim", limit=2)
    assert [lead.url for lead in leads] == ["https://example.test/good", "https://example.test/second"]
