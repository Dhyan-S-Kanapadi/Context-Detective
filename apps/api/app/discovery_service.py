"""Explicit, owner-scoped orchestration of web discovery and ingestion."""
from dataclasses import dataclass
from datetime import datetime, timezone
import time
from uuid import UUID

from sqlalchemy import select

from .evidence_repository import UncertainCommitError
from .safe_fetch import FetchRejected, fetch_source
from .source_extraction import ExtractionRejected
from .web_ingestion import LeaseExpired, ingest_web_source
from .models import Investigation, Job


@dataclass(frozen=True)
class DiscoveryResult:
    source_ids: tuple[UUID, ...]
    rejected: int
    unchanged: int
    budget_exhausted: bool = False


def _require_current_lease(factory, lease, owner_scope):
    if lease is None:
        return
    with factory() as session:
        row = session.execute(select(Job, Investigation.owner_scope).join(Investigation, Investigation.id == Job.investigation_id).where(Job.investigation_id == lease[0])).one_or_none()
        if not row or row[1] != owner_scope or row[0].state != "running" or row[0].lease_token != lease[1] or not row[0].lease_expires_at or row[0].lease_expires_at <= datetime.now(timezone.utc):
            raise LeaseExpired("worker lease is no longer valid")


def discover_and_ingest(query, *, owner_scope, search_provider, factory, store, limit=5, fetch=fetch_source, ingest=ingest_web_source, lease=None, max_seconds=45):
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
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)) or not 0 < max_seconds <= 120:
        raise ValueError("discovery budget must be greater than zero and at most 120 seconds")
    deadline = time.monotonic() + max_seconds
    _require_current_lease(factory, lease, owner_scope)
    leads = search_provider.search(query, limit=limit)
    source_ids, rejected, unchanged, seen = [], 0, 0, set()
    budget_exhausted = False
    for lead in leads[:limit]:
        if time.monotonic() >= deadline:
            budget_exhausted = True
            break
        if lead.url in seen:
            continue
        seen.add(lead.url)
        try:
            _require_current_lease(factory, lease, owner_scope)
            fetched = fetch(lead.url)
            if fetched.url != lead.url:
                raise FetchRejected("source URL changed")
            kwargs = {"title": lead.title, "visibility": "private", "owner_scope": owner_scope, "discovery_provider": lead.provider}
            if lease is not None:
                kwargs["lease"] = lease
            source_id, action = ingest(factory, store, fetched, **kwargs)
            source_ids.append(source_id)
            unchanged += action == "unchanged"
        except UncertainCommitError:
            raise
        except (FetchRejected, ExtractionRejected, ValueError):
            rejected += 1
    return DiscoveryResult(tuple(source_ids), rejected, unchanged, budget_exhausted)


def discover_public_image_and_ingest(image_url, *, owner_scope, image_provider, factory, store, limit=5, fetch=fetch_source, ingest=ingest_web_source, lease=None, max_seconds=45):
    """Search an explicitly supplied public URL and import matching pages privately.

    The caller authorizes disclosure of this URL to the image provider. The
    provider validates it; this function never publishes a local image. Matches
    remain untrusted leads and pass through the regular safe-fetch boundary.
    """
    class PublicImageSearch:
        def search(self, _query, *, limit):
            return image_provider.search_public_image(image_url, limit=limit)

    return discover_and_ingest("public image search", owner_scope=owner_scope,
                               search_provider=PublicImageSearch(), factory=factory,
                               store=store, limit=limit, fetch=fetch, ingest=ingest,
                               lease=lease, max_seconds=max_seconds)
