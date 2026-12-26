"""Explicit, owner-scoped orchestration of web discovery and ingestion."""
from dataclasses import dataclass
from uuid import UUID

from .evidence_repository import UncertainCommitError
from .safe_fetch import FetchRejected, fetch_source
from .source_extraction import ExtractionRejected
from .web_ingestion import ingest_web_source


@dataclass(frozen=True)
class DiscoveryResult:
    source_ids: tuple[UUID, ...]
    rejected: int
    unchanged: int


def discover_and_ingest(query, *, owner_scope, search_provider, factory, store, limit=5, fetch=fetch_source, ingest=ingest_web_source, lease=None):
    """Search once, then fetch up to limit leads; only private evidence is created.

    Caller must explicitly authorize disclosure of the query to the provider.
    Unexpected database errors and uncertain commits propagate, stopping the batch.
    """
    if not isinstance(owner_scope, str) or not owner_scope.strip():
        raise ValueError("a trusted owner scope is required")
    if not isinstance(query, str) or not query.strip() or len(query) > 2000:
        raise ValueError("query must contain 1 to 2000 characters")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 5:
        raise ValueError("limit must be from 1 to 5")
    leads = search_provider.search(query, limit=limit)
    source_ids, rejected, unchanged, seen = [], 0, 0, set()
    for lead in leads[:limit]:
        if lead.url in seen:
            continue
        seen.add(lead.url)
        try:
            fetched = fetch(lead.url)
            if fetched.url != lead.url:
                raise FetchRejected("source URL changed")
            kwargs = {"title": lead.title, "visibility": "private", "owner_scope": owner_scope}
            if lease is not None:
                kwargs["lease"] = lease
            source_id, action = ingest(factory, store, fetched, **kwargs)
            source_ids.append(source_id)
            unchanged += action == "unchanged"
        except UncertainCommitError:
            raise
        except (FetchRejected, ExtractionRejected, ValueError):
            rejected += 1
    return DiscoveryResult(tuple(source_ids), rejected, unchanged)
