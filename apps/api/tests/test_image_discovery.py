import io
import json
import socket

import pytest

from app.image_discovery import SerpApiLens
from app.web_discovery import DiscoveryUnavailable


def resolve_to(address):
    return lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))]


def test_lens_returns_bounded_results_without_fetching_leads():
    calls = []
    def opener(request, timeout):
        calls.append((request, timeout))
        return io.BytesIO(json.dumps({"visual_matches": [{"link": "https://example.test/a", "title": "A"}, {"link": "file:///secret", "title": "bad"}, {"link": "https://example.test/b", "title": "B"}]}).encode())
    leads = SerpApiLens("test-key", opener=opener, resolver=resolve_to("93.184.216.34")).search_public_image("https://example.test/image.png", limit=1)
    assert len(calls) == 1 and len(leads) == 1
    assert leads[0].url == "https://example.test/a" and leads[0].provider == "serpapi_lens"


def test_lens_rejects_invalid_url_and_redacts_errors():
    def opener(*args, **kwargs): raise RuntimeError("secret")
    provider = SerpApiLens("test-key", opener=opener, resolver=resolve_to("93.184.216.34"))
    with pytest.raises(ValueError): provider.search_public_image("file:///private")
    with pytest.raises(DiscoveryUnavailable) as exc: provider.search_public_image("https://example.test/image.png")
    assert "secret" not in str(exc.value) and "test-key" not in str(exc.value)


@pytest.mark.parametrize("address", ["127.0.0.1", "169.254.169.254", "::ffff:10.0.0.1", "ff02::1"])
def test_lens_never_sends_private_image_hosts_to_provider(address):
    calls = []
    provider = SerpApiLens("test-key", resolver=resolve_to(address), opener=lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match="public HTTPS"):
        provider.search_public_image("https://example.test/image.png")
    assert calls == []


def test_lens_skips_malformed_and_duplicate_results():
    matches = [
        {"link": "http://example.test/insecure", "title": "insecure"},
        {"link": "https://example.test:80/wrong", "title": "wrong port"},
        {"link": "https://example.test:invalid/a", "title": "bad port"},
        {"link": "https://example.test/\nunsafe", "title": "control"},
        {"link": "https://example.test/" + "x" * 4096, "title": "long"},
        {"link": "https://example.test/good", "title": "good"},
        {"link": "https://example.test/good", "title": "duplicate"},
        {"link": "https://example.test/second", "title": "second"},
    ]
    provider = SerpApiLens("test-key", resolver=resolve_to("93.184.216.34"),
                           opener=lambda *args, **kwargs: io.BytesIO(json.dumps({"visual_matches": matches}).encode()))
    leads = provider.search_public_image("https://example.test/image.png", limit=2)
    assert [lead.url for lead in leads] == ["https://example.test/good", "https://example.test/second"]
