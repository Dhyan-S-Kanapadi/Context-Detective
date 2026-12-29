import uuid

import pytest

from app.discovery_service import discover_and_ingest, discover_public_image_and_ingest
from app.evidence_repository import UncertainCommitError
from app.safe_fetch import FetchRejected, FetchedSource
from app.web_discovery import DiscoveryLead


class Search:
    def __init__(self, leads): self.leads, self.calls = leads, []
    def search(self, query, *, limit):
        self.calls.append((query, limit))
        return self.leads


def test_discovery_is_bounded_and_imports_only_owner_private_records():
    leads = [DiscoveryLead("https://example.test/a", "A", "untrusted"), DiscoveryLead("https://example.test/b", "B", "untrusted"), DiscoveryLead("https://example.test/c", "C", "untrusted")]
    provider, fetched, imported = Search(leads), [], []
    source_id = uuid.uuid4()
    def fetch(url):
        fetched.append(url)
        if url.endswith("/b"): raise FetchRejected("blocked")
        return FetchedSource(url, "text/plain", b"untrusted bytes")
    def ingest(factory, store, source, **kwargs):
        imported.append(kwargs)
        return source_id, "created"
    result = discover_and_ingest("claim", owner_scope="owner-a", search_provider=provider, factory=None, store=None, limit=2, fetch=fetch, ingest=ingest)
    assert provider.calls == [("claim", 2)] and fetched == [lead.url for lead in leads[:2]]
    assert imported == [{"title": "A", "visibility": "private", "owner_scope": "owner-a", "discovery_provider": "tavily"}]
    assert result.source_ids == (source_id,) and result.rejected == 1


def test_uncertain_commit_stops_batch_and_requires_owner():
    provider = Search([DiscoveryLead("https://example.test/a", "A", ""), DiscoveryLead("https://example.test/b", "B", "")])
    fetched = []
    def fetch(url):
        fetched.append(url)
        return FetchedSource(url, "text/plain", b"text")
    def uncertain(*args, **kwargs): raise UncertainCommitError("operation")
    with pytest.raises(ValueError): discover_and_ingest("query", owner_scope=None, search_provider=provider, factory=None, store=None)
    assert provider.calls == []
    with pytest.raises(UncertainCommitError):
        discover_and_ingest("query", owner_scope="owner", search_provider=provider, factory=None, store=None, fetch=fetch, ingest=uncertain)
    assert fetched == ["https://example.test/a"]


def test_discovery_budget_stops_starting_more_fetches(monkeypatch):
    import app.discovery_service as module
    provider = Search([DiscoveryLead("https://example.test/a", "A", ""), DiscoveryLead("https://example.test/b", "B", "")])
    times = iter([0, 1, 50])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))
    fetched = []
    def fetch(url):
        fetched.append(url)
        return FetchedSource(url, "text/plain", b"text")
    result = discover_and_ingest("query", owner_scope="owner", search_provider=provider, factory=None, store=None, max_seconds=45, fetch=fetch, ingest=lambda *args, **kwargs: (uuid.uuid4(), "created"))
    assert result.budget_exhausted and fetched == ["https://example.test/a"]


def test_public_image_discovery_imports_matching_pages_privately():
    calls, imports = [], []
    class ImageProvider:
        def search_public_image(self, image_url, *, limit):
            calls.append((image_url, limit))
            return [DiscoveryLead("https://example.test/match", "Match", "", "serpapi_lens")]
    source_id = uuid.uuid4()
    def ingest(factory, store, source, **kwargs):
        imports.append((source.url, kwargs))
        return source_id, "created"
    result = discover_public_image_and_ingest(
        "https://example.test/public.png", owner_scope="owner-a", image_provider=ImageProvider(),
        factory=None, store=None, fetch=lambda url: FetchedSource(url, "text/plain", b"source"), ingest=ingest)
    assert calls == [("https://example.test/public.png", 5)]
    assert result.source_ids == (source_id,)
    assert imports == [("https://example.test/match", {"title": "Match", "visibility": "private", "owner_scope": "owner-a", "discovery_provider": "serpapi_lens"})]


def test_public_image_discovery_rejects_missing_owner_before_provider_call():
    class ImageProvider:
        def search_public_image(self, *args, **kwargs):
            pytest.fail("provider must not be called")
    with pytest.raises(ValueError, match="owner"):
        discover_public_image_and_ingest("https://example.test/image.png", owner_scope="", image_provider=ImageProvider(), factory=None, store=None)
