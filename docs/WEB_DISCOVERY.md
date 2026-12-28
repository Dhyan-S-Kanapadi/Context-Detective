# Web discovery

Web discovery is disabled by default. Enable only where investigation owners
have authorized their original claims being sent to Tavily:

```powershell
$env:CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED = "true"
$env:CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED = "true"
$env:TAVILY_API_KEY = "<set locally; do not commit>"
$env:CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY = "<shared private evidence directory>"
```

Configure `DATABASE_URL`, `CONTEXT_DETECTIVE_UPLOAD_DIRECTORY`, and the local
CLIP model cache as for stored retrieval. The worker validates required settings
before loading the model. Enabling web
discovery without stored retrieval, a Tavily key, or an evidence directory
causes startup to fail with the missing setting names, without printing values.
At most five leads are fetched, and accepted sources are stored privately for the
investigation owner. Sources are untrusted and do not establish a verdict.
Provider results are filtered to HTTPS URLs on port 443 before they count toward
the lead limit; safe fetch then validates DNS and the response independently.
New sources are embedded locally and matching results are recorded in a separate internal `web_retrieval`
artifact after a lease check. Candidate limits can exclude a discovered source;
the previous stored-retrieval artifact remains unchanged.
Each newly stored source version records its original-byte hash, fetch time,
content type, extraction version and discovery provider. An unchanged reimport
keeps the existing version and its original provenance; it is not a separate
fetch-event audit log.
The worker renews the job lease every 15 seconds while processing. If renewal
fails, later writes still require a valid lease and cannot complete an expired job.
Before a provider search and each source fetch, the worker checks that the lease
and investigation owner still match. A request already in flight cannot be
cancelled by a subsequent lease expiry.
The discovery service uses a 45-second budget to decide whether to start another
lead fetch (bounded to 120 seconds if called explicitly with a different budget).
It cannot interrupt a request already in flight. Individual source fetches use a
shared time budget checked between DNS, request, headers and body, but blocking
DNS and slowly streamed headers do not have a proven end-to-end deadline.

The internal `web_discovery` artifact records accepted, rejected and unchanged
counts plus whether the lead-start budget was exhausted, including zero accepted results. It does not include provider snippets,
URLs, credentials or claim text. A provider failure is recorded as
`provider_unavailable`, not as a successful zero-result search.

The SerpApi Lens adapter is separate and accepts an already-public image URL;
it never publishes uploaded images. Calling it sends that URL to SerpApi.
For explicitly authorized use, `discover_public_image_and_ingest` in
`app.discovery_service` sends a supplied public URL to the image provider and
passes returned page leads through the same safe fetch, private owner-scoped
storage and optional lease checks as text discovery.
The separate operator authorization command records one already-public URL for
an owner's queued investigation after explicit disclosure confirmation:

```powershell
python -m app.image_search_authorization --investigation-id "<investigation-uuid>" --owner-scope "<trusted-owner>" --public-image-url "<already-public-https-image-url>" --confirm-public-image-disclosure
```

It requires `DATABASE_URL` and migration `0006_image_search_consent`. Run it
before a worker claims the job. The URL must not contain credentials, a query
string or fragment; it is stored in the local database. The operator must ensure
it represents the investigation image and is authorized for public disclosure.
Owner scope is a trusted local identifier, not authentication. Repeating the
same authorization is idempotent; replacing it is not supported. Authorization
alone does not start a provider request or enable worker image search. The
provider independently validates public DNS before sending any URL.

To withdraw an authorization for an investigation owned by the trusted local
operator, run:

```powershell
python -m app.image_search_authorization --investigation-id "<investigation-uuid>" --owner-scope "<trusted-owner>" --revoke
```

Revocation removes the authorization for future lookups and retries, including
when a job is running. It cannot stop a request already in flight, and a worker
that has already read the authorization may still start its request after the
revocation. To replace a URL, revoke it and authorize the new URL while the job
is still queued. These local owner checks do not provide public authentication.

To enable the worker's authorized public-image search, set the following in the
worker environment in addition to `DATABASE_URL`, upload directory and CLIP
model configuration:

```powershell
$env:CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED = "true"
$env:CONTEXT_DETECTIVE_IMAGE_DISCOVERY_ENABLED = "true"
$env:SERPAPI_API_KEY = "<set locally; do not commit>"
$env:CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY = "<shared private evidence directory>"
```

The worker checks the authorization, owner and active lease before calling the
provider; without authorization it makes no image-provider request. It never
publishes the private upload. Results pass through safe fetch and owner-private
ingestion, then local embedding and retrieval. Internal `image_discovery` and
`image_web_retrieval` artifacts contain counts and candidate references, not
the supplied image URL. A provider failure is recorded separately and does not
prevent the text and image provider paths from being attempted independently.
Worker retries can repeat a provider request and incur another charge; stopping
or losing a lease cannot cancel an already in-flight network request. The shared
API has no user-facing consent field yet; this operator flow is local-only.
An operator can run the service from `apps/api` after setting `DATABASE_URL`
and `SERPAPI_API_KEY` locally:

```powershell
python -m app.image_discovery_cli --public-image-url "<already-public-image-url>" --owner-scope "<trusted-owner>" --evidence-directory "<private-evidence-directory>" --limit 5 --confirm-external-request
```

This sends the supplied URL to SerpApi and fetches returned source pages; both
the provider call and source requests require operator authorization and may
incur costs. The owner scope is a trusted local identifier, not authentication.
The command outputs counts, not URLs, content or credentials. Imports commit per
source, so a later failure can leave earlier imports committed. An uncertain
commit retains files for reconciliation; automatic reconciliation is pending.
Before sending it, the adapter requires the hostname to resolve locally only
to public addresses; private, link-local, loopback and multicast addresses are
rejected. SerpApi resolves and fetches the URL independently, so this local
check cannot control its later DNS resolution. Use only URLs intended for public
disclosure, without private tokens or sensitive query parameters.
Configure the provider key locally, and do not log request URLs since SerpApi
requires its key in the query string. The user reported a successful live
SerpApi smoke request returning one valid lead for a public synthetic image;
this does not verify match quality or worker integration.

## Controlled live checks

With provider keys set in the local environment, from `apps/api` run:

```powershell
python -m app.discovery_smoke tavily --confirm-external-request
python -m app.discovery_smoke serpapi --public-image-url <public-synthetic-image-url> --confirm-external-request
```

Each command makes at most one potentially billable provider request. Tavily
receives a fixed synthetic query; SerpApi receives the supplied already-public
image URL. The command prints only the provider and number of valid leads. A
successful request with zero leads confirms connectivity, not search quality.

## Authorized worker live smoke

For a separate live check of the authorized worker path, prepare a **disposable
test database** migrated through `0006_image_search_consent`, an existing CLIP
cache, and a local synthetic image whose bytes correspond to an already-public
URL. Set `POSTGRES_TEST_DATABASE_URL` and `SERPAPI_API_KEY` locally, then run
from `apps/api`:

```powershell
python -m app.live_image_worker_smoke --image-root "<trusted-local-image-root>" --image-path "<relative-synthetic-image-path>" --public-image-url "<url-of-the-same-public-image>" --model-cache "<local-clip-cache>" --confirm-image-matches-url --confirm-disposable-database --confirm-external-request
```

The command makes one potentially billable image-provider request and may fetch
returned pages. It does not upload the local image. It runs the worker runner
with a synthetic leased job, not the background scheduler. It outputs counts
only and keeps the incomplete-pipeline result; zero accepted sources can still
mean the provider request completed. On success it deletes its own investigation,
private sources and temporary files; compatible embedding cache entries may be
shared and are retained. If a database outcome is uncertain or cleanup fails,
it preserves the temporary directory and reports its owner and path for manual
reconciliation. Do not delete those files until database references and the
reconciliation ledger have been checked. Use a trusted stable image directory;
the local validation does not defend against concurrent file replacement.

For an offline integration check with real cached CLIP and an injected synthetic
provider, `tests/authorized_image_worker_clip_smoke.py` uses
`POSTGRES_TEST_DATABASE_URL` and optionally `CLIP_TEST_MODEL_CACHE`. Its reported
result is not a live-provider check or a retrieval-quality benchmark.

For a repeatable fresh-database migration and focused PostgreSQL regression on
Windows, start the existing isolated `context-detective-3a-test` database and
run from the repository root:

```powershell
.\scripts\test-fresh-postgres.ps1 -Focused
```

Omit `-Focused` for the full API suite. The helper checks the Compose project
and service labels, creates a uniquely named disposable database, applies the
Alembic chain, runs tests in a temporary container, and removes only the database
it created. It requires the existing test image and network and downloads test
dependencies into the temporary container; it does not delete Docker volumes.
