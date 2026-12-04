# Status

## Implemented

- Milestone 2 backend foundation: SQLAlchemy models and Alembic migration, local image storage, local-only server-derived identity, planned investigation routes, and a separate worker process.
- The default runner ends jobs with `pipeline_not_implemented`; it never manufactures a factual report.

## Checks

- `python -m pytest` in `apps/api`: passed, 18 tests. This includes OpenAPI validation and fixture schema/state consistency checks.
- `docker compose config`: passed.
- Local FastAPI runtime check: passed, `GET /health` returned `{"status":"ok"}`; the temporary server was stopped.
- Evidence persistence/storage checkpoint: isolated Compose PostgreSQL ran `tests/test_evidence_postgres.py` with 5 passing tests, including fresh-session byte/hash readback, real constraint-failure compensation, and failed replacement preservation. The focused storage suite ran 11 tests and the complete API suite ran 32 tests successfully in the isolated Compose environment. Original-byte storage uses staged unique keys.
- Commit outcomes now use conservative compensation: known pre-COMMIT failures and PostgreSQL `IntegrityError` clean only the operation's new files. Other COMMIT exceptions retain files and write a content-free reconciliation-needed ledger entry. Deterministic unit fault injection covers that path separately from PostgreSQL coverage; automatic reconciliation remains pending.
- Local manifest ingestion: versioned JSON validation, dry run, trusted public/private scope options, deterministic passage chunking, original-byte storage, scoped source idempotency, and per-record PostgreSQL transactions are implemented. The isolated Compose API suite passed 37 tests, including manifest create → unchanged → updated coverage. A real synthetic CLI smoke test also returned `created: 1`, then `unchanged: 1`, then `updated: 1`; a fresh PostgreSQL session verified one passage, one image, the changed caption, and the original article hash.
- Embedding/cache implementation: the pinned local CLIP adapter, normalized vector validation, token-bounded segmentation, pgvector Alembic migration, version-aware cache tables, and embedding CLI are implemented. Python compilation passed. PostgreSQL migration/integration and real CLIP inference are not verified because Docker Desktop's Linux engine was unavailable when the isolated image rebuild was attempted.

## Limitations and next step

Retrieval, web search, verification, frontend, and AWS remain out of scope. Embedding PostgreSQL verification and real-model smoke testing remain blocked by Docker availability. Automatic reconciliation of retained files after uncertain commit outcomes and garbage collection of superseded originals remain pending.

## Frontend handoff

Use `contracts/openapi.yaml` and `contracts/fixtures/` as the development contract. Do not scaffold `apps/web/` in this branch; create the typed client and UI on `feat/frontend`.
