# Status

## Implemented

- Milestone 2 backend foundation: SQLAlchemy models and Alembic migration, local image storage, local-only server-derived identity, planned investigation routes, and a separate worker process.
- The default runner ends jobs with `pipeline_not_implemented`; it never manufactures a factual report.

## Checks

- `python -m pytest` in `apps/api`: passed, 18 tests. This includes OpenAPI validation and fixture schema/state consistency checks.
- `docker compose config`: passed.
- Local FastAPI runtime check: passed, `GET /health` returned `{"status":"ok"}`; the temporary server was stopped.
- Docker runtime health check: blocked because Docker Desktop's Linux engine was not running (`//./pipe/dockerDesktopLinuxEngine` was unavailable). No services were started and no volumes were deleted.
- Milestone 2 PostgreSQL integration tests are blocked by the same unavailable Docker engine. SQLite was not substituted for PostgreSQL locking/recovery coverage.
- Evidence persistence/storage checkpoint: isolated Compose PostgreSQL ran `tests/test_evidence_postgres.py` with 5 passing tests, including fresh-session byte/hash readback, real constraint-failure compensation, and failed replacement preservation. Original-byte storage uses staged unique keys; ambiguous commit reconciliation remains pending.

## Limitations and next step

PostgreSQL integration execution remains unverified until Docker Desktop's Linux engine runs. Retrieval, web search, embeddings, verification, frontend, and AWS remain out of scope.

## Frontend handoff

Use `contracts/openapi.yaml` and `contracts/fixtures/` as the development contract. Do not scaffold `apps/web/` in this branch; create the typed client and UI on `feat/frontend`.
