# Status

## Implemented

- Milestone 1 foundation branch with project guidance, OpenAPI v1, synthetic fixtures, a health-only FastAPI service, and local Compose definition.
- No investigation business endpoints, persistence, workers, retrieval, providers, frontend, or AWS resources.

## Checks

- `python -m pytest` in `apps/api`: passed, 18 tests. This includes OpenAPI validation and fixture schema/state consistency checks.
- `docker compose config`: passed.
- Local FastAPI runtime check: passed, `GET /health` returned `{"status":"ok"}`; the temporary server was stopped.
- Docker runtime health check: blocked because Docker Desktop's Linux engine was not running (`//./pipe/dockerDesktopLinuxEngine` was unavailable). No services were started and no volumes were deleted.

## Limitations and next step

Only `GET /health` is runnable. The planned investigation endpoints are contract-only. Milestone 2 adds PostgreSQL-backed durable jobs and lifecycle handling.

## Frontend handoff

Use `contracts/openapi.yaml` and `contracts/fixtures/` as the development contract. Do not scaffold `apps/web/` in this branch; create the typed client and UI on `feat/frontend`.
