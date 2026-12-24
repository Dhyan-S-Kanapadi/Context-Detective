import io
import json

import pytest

from app.image_discovery import SerpApiLens
from app.web_discovery import DiscoveryUnavailable


def test_lens_returns_bounded_results_without_fetching_leads():
    calls = []
    def opener(request, timeout):
        calls.append((request, timeout))
        return io.BytesIO(json.dumps({"visual_matches": [{"link": "https://example.test/a", "title": "A"}, {"link": "file:///secret", "title": "bad"}, {"link": "https://example.test/b", "title": "B"}]}).encode())
    leads = SerpApiLens("test-key", opener=opener).search_public_image("https://example.test/image.png", limit=1)
    assert len(calls) == 1 and len(leads) == 1
    assert leads[0].url == "https://example.test/a" and leads[0].provider == "serpapi_lens"


def test_lens_rejects_invalid_url_and_redacts_errors():
    def opener(*args, **kwargs): raise RuntimeError("secret")
    provider = SerpApiLens("test-key", opener=opener)
    with pytest.raises(ValueError): provider.search_public_image("file:///private")
    with pytest.raises(DiscoveryUnavailable) as exc: provider.search_public_image("https://example.test/image.png")
    assert "secret" not in str(exc.value) and "test-key" not in str(exc.value)
