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
- Embeddings: isolated PostgreSQL migration `0005_embeddings` applied; concurrent cache insertion, repeat reuse, and private-owner isolation tests passed. A real CPU CLIP smoke generated image and text vectors (512 dimensions), verified normalized vectors in a fresh PostgreSQL session, and repeated with two cache hits and inference disabled. The full API suite passed 44 tests on 2026-12-24.
- Interrupted embedding resume: an injected failure on the second text segment left the first segment committed and no cache entry for the failed inference; a retry reused the first and created only the second. The focused PostgreSQL and embedding suite passed 8 tests on 2026-12-24.
- Milestone 3C first slice: PostgreSQL retrieval combines lexical passage search with compatible CLIP text/image vectors using reciprocal-rank fusion. Public and matching-owner private visibility are filtered before ranking. The complete isolated PostgreSQL API suite passed 48 tests on 2026-12-24, including lexical fusion, model isolation, owner filtering and image metadata.
- Stored retrieval continuation: opt-in durable worker preparation/retrieval persists internal candidate references only while its lease is valid and still returns `pipeline_not_implemented`. A three-query synthetic retrieval sanity evaluation achieved 3/3 recall@1; this is not a real-world benchmark. The isolated PostgreSQL API suite passed 50 tests on 2026-12-24.
- Real-model worker smoke on 2026-12-24: pinned CLIP generated synthetic text and image embeddings, the worker found the source with two candidates, and the investigation finished with no verdict and `pipeline_not_implemented`. Long claims now embed every segment in bounded batches and average their normalized vectors. The isolated PostgreSQL API suite passed 50 tests after this change.
- Retrieval overlap sanity test: on 2026-12-24, a controlled PostgreSQL case with related flood descriptions and conflicting dates returned the intended source at rank 1 of 3 and excluded another owner's private source. The focused retrieval suite passed 5 tests. This handcrafted case is not a real-world benchmark.
- Milestone 4 initial slice: an opt-in Tavily text-search adapter returns bounded, untrusted discovery leads. Two offline tests passed; no live provider call or worker integration has been verified.
- Safe-fetch boundary: HTTPS-only public-address DNS validation with pinned IP and TLS hostname verification; redirects, compression, non-text responses and responses over 2 MB are rejected. The offline discovery/fetch suite passed 12 tests. Live fetching and worker integration remain unverified.
- Source extraction: UTF-8 HTML/plain-text extraction preserves the fetched-byte SHA-256, excludes script/style and other non-content blocks, and rejects empty, unsupported, or oversized text. The offline discovery/fetch/extraction suite passed 18 tests. The simple HTML extractor is not a main-article detector and may include navigation or omit non-UTF-8 sources.
- Web-source persistence: extracted text and original bytes can be stored with a URL-derived scoped source identity, versioned fingerprint and serialized same-source imports. PostgreSQL tests verified created/unchanged/updated behavior, original-byte readback and rollback cleanup. The focused storage/fetch/extraction/ingestion suite passed 24 tests; no live web source was fetched.
- Explicit discovery service: bounded text-search leads are passed through safe fetch, extraction and owner-private persistence. An uncertain commit stops the batch. The offline discovery and PostgreSQL ingestion suite passed 24 tests, including an injected-provider-to-database test. No live external search was made.
- Image discovery: an explicit SerpApi Lens adapter accepts an already-public HTTPS image URL and returns bounded untrusted leads. An optional database lease guard prevents expired jobs from committing web sources. The focused offline/PostgreSQL suite passed 19 tests. No live provider calls were made because Tavily and SerpApi credentials were not configured.

## Limitations and next step

Stored retrieval requires explicit worker opt-in, installed embedding dependencies, model weights and shared upload storage. A realistic retrieval quality evaluation remains pending; the synthetic smoke is not a benchmark. Web discovery, safe fetching, extraction and persistence are not yet connected to the worker; image discovery and live-provider tests remain pending. Verification, frontend, and AWS remain out of scope. Automatic reconciliation of retained files after uncertain commit outcomes and garbage collection of superseded originals remain pending.

## Frontend handoff

Use `contracts/openapi.yaml` and `contracts/fixtures/` as the development contract. Do not scaffold `apps/web/` in this branch; create the typed client and UI on `feat/frontend`.
