# Runtime database connection and failure bounds

A running API process used to create a new SQLAlchemy engine and default
pool on every protected request. It now owns one lazily constructed,
thread-safe session factory per ASGI lifespan. Each request has its own
session; shutdown disposes the pool. No engine is constructed by liveness
or rejected authentication. Run Uvicorn with its normal lifespan enabled.

The API and worker select the bounded PostgreSQL runtime factory:

| Limit | Default |
| --- | --- |
| Connections per process | 5, no overflow |
| Pool checkout wait | 5 seconds |
| PostgreSQL connect timeout (per address) | 5 seconds |
| Lock timeout (per lock acquisition) | 5 seconds |
| Statement timeout (per statement) | 30 seconds |

The worker's renewal/finalization fencing and the API's idempotent create
compensation remain unchanged. The worker fails with a sanitized message
and nonzero exit on a database error escaping its job loop. Do not reset
job leases or repeat an uncertain commit: a subsequent worker can recover
expired jobs. A supervisor must decide its restart policy.

Synchronous database work in the async upload route runs in Starlette's
thread pool, not the event loop. The existing OpenAPI 503 error envelope
is used on database-unavailable reads and writes; no public route or
schema changes. `GET /health` is still process liveness, **not database,
worker, model, or deployment readiness**. No credentials, database
exception details, or claim content are returned on database errors.

The bounded defaults are internal service settings; operator/CLI
ingestion, migration and benchmark connection policies are unchanged.
Control the number of API and worker replicas when budgeting the
database connection count. PostgreSQL URL startup options are retained,
with service statement/lock limits appended last. This is not a single
request deadline: repeated statements, connecting to multiple addresses,
DNS and established-network failure can take longer. Connection pool
checkout and database query bounds do not cap queued HTTP requests,
thread-pool contention, inference, or storage operation time. Do not
treat this as load-tested capacity or readiness.

## Verify on an isolated database

Use a disposable PostgreSQL/pgvector database migrated to head and set
`POSTGRES_TEST_DATABASE_URL`. From `apps/api`:

```bash
python -m pytest -q tests/test_runtime_database.py tests/test_api_persistence_postgres.py tests/test_jwt_auth.py tests/test_worker_lifecycle.py tests/test_contract.py
```

The suite exercises a refused loopback connection, a synthetic stalled
loopback handshake, actual database statement and advisory-lock timeouts,
pool saturation/recovery, lazy creation/reuse/disposal, and liveness
during a blocked upload transaction. It never contacts an external
provider. The local signed-auth separate-process smoke is documented in
[LOCAL_RELEASE_HANDOFF.md](LOCAL_RELEASE_HANDOFF.md). Independent
continuous readiness and production observability remain open.
