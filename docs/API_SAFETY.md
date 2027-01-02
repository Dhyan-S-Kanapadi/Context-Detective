# API deployment and upload persistence safety

## Local-only access

The existing shared local owner is not an identity provider. It is accessible
only with both an explicit `CONTEXT_DETECTIVE_ENV=development` (or `test`) and
`CONTEXT_DETECTIVE_LOCAL_AUTH_ENABLED=true`; all other environment names,
including an unset environment, reject startup if the local bypass is enabled.
When the bypass is off and no complete trusted JWT configuration is set,
protected investigation routes return the existing contract's standard 401
error without opening a database session or saving an original upload. Health remains a liveness check, not readiness for deployment.

The local Compose API now explicitly sets the development environment and
exposes its container port only on host loopback (127.0.0.1:8000). That boundary
does not protect from other processes on the host or container network.
Do not expose or proxy the local development service publicly, or use these
settings for shared/staging/production deployments. The optional signed access-token adapter below provides locally tested
issuer/subject verification and owner isolation. Actual identity provider
integration, TLS, access limits and AWS deployment still require coordination. No credentials,
identity provider, cloud resources or external deployment are added here.


## Signed user access-token mode (locally tested, not deployed)

The API has an opt-in, provider-neutral verifier based on
[PyJWT 2.15.1](https://pypi.org/project/PyJWT/2.15.1/) with the crypto extra.
The narrow access-token profile follows the relevant verification guidance
in [RFC 9068](https://www.rfc-editor.org/rfc/rfc9068.html) but is deliberately
not a complete OAuth/OIDC integration. Configure all three environment
variables together, with `CONTEXT_DETECTIVE_LOCAL_AUTH_ENABLED=false`:

- `CONTEXT_DETECTIVE_JWT_ISSUER`: exact trusted HTTPS issuer identifier;
- `CONTEXT_DETECTIVE_JWT_AUDIENCE`: dedicated API resource identifier;
- `CONTEXT_DETECTIVE_JWT_JWKS_FILE`: path to a trusted operator-provisioned
  public-only RSA JWKS. Do not mount or store signing private keys in the API.

Incomplete configuration, malformed key files or simultaneous local bypass
fail startup. With neither mode configured, protected routes fail closed.
The issuer must be configured to issue the dedicated audience and scope
`context-detective:investigate` **only for delegated authenticated human
users**. Do not grant that scope to a machine/client-credentials flow or
allow a client to choose another user's subject. No real identity provider
has been selected or configured.

The keyset is read once at application creation (maximum 16 keys, 64 KiB),
with unique `kid` values and 2048–4096 bit RSA public keys, exponent 65537.
It accepts a curated local JWKS containing `kty`, `kid`, `n`, `e` and
optionally `alg=RS256`, `use=sig`, `key_ops=["verify"]`; additional
parameters, private key material, remote certificate URLs and duplicate
JSON members are rejected. Publish new verified keys in the curated file,
restart all instances to load it, overlap the previous key until its
outstanding tokens expire, and then remove it and restart. Emergency key
revocation also requires replacing the file and restarting every instance;
there is no automatic issuer discovery, refresh, or revocation introspection.

Matched investigation routes authenticate before body parsing, database
access or original-file persistence. The bearer token is bounded at 8 KiB,
has exactly one Authorization header, uses RS256 and explicit access-token
type `at+jwt` or `application/at+jwt` with a configured `kid`. Other JOSE
headers, algorithms, embedded/remote keys, ambiguous JSON and ID tokens are
rejected. The maintained verifier checks signature, exact issuer, API
audience, expiry, issued-at, and not-before if present. The adapter also
requires integer NumericDate values, a positive lifetime no longer than
one hour, one exact resource audience, and nonempty `sub`, `jti`,
`client_id`, and required scope. Invalid credentials produce the existing
generic 401 JSON and Bearer challenge; no token or raw claims are logged.

Only verified issuer and stable subject determine owner scope (a namespaced
SHA-256 of an unambiguous encoded pair). This fits the existing 128-character
DB field, is stable across signing-key rotation, and is distinct from the
shared development user. The hash is a pseudonymous identifier, not a
secret or anonymization guarantee. Request headers cannot select an owner.
All create/replay, list, and get operations use the existing scope-specific
database queries. Old shared-local data is not automatically reassigned.
The worker continues to apply its persisted owner checks to private evidence.

No change to the canonical response schemas or frontend implementation is
included. Before public use, select and configure a real issuer and user
authorization flow (ensure token type, audience, TTL, dedicated scope and
stable subjects match), agree on frontend sign-in/session and error behavior,
verify real tokens from the chosen service, provision and rotate trusted
keys, and establish revocation, TLS, request/rate limits and security
monitoring. The API is not an authorization server and does not implement
login, session refresh, permission grants, account management or token
issuance. Signed bearer tokens are replayable until expiry or key revocation;
the API's idempotency semantics apply to investigation creation, not token
replay. No production deployment or external service call was made.

## Upload transaction boundary

The POST endpoint validates the optional Idempotency-Key length (1 to 255;
whitespace-only is invalid) before saving an original. Each attempt gets a
new storage key. Investigation, asset, queued job and owner-scoped replay
record are flushed in one transaction before COMMIT. PostgreSQL's
`uq_idempotency_owner_key` unique constraint arbitrates competing requests
across processes; after a confirmed rollback of the loser, it retrieves the
winner under the same owner. Identical claim/timezone/image-byte digest
returns the winner's investigation ID, and a mismatched fingerprint returns
409. The loser removes only its own newly written file; the winner's bytes
and rows are untouched.

A confirmed pre-COMMIT rollback permits removing the attempted upload. If
COMMIT acknowledgement is lost or rollback fails, the new original stays at
its original storage key because a persisted row may still reference it.
The client receives a retryable 503 and may use the same idempotency key to
recover the committed investigation. No server response or log contains claim
text, provider errors, or credentials; a sanitized internal warning records
the retained storage key. Cleanup failure also retains the original.
Requests without an idempotency key cannot guarantee deduplication on an
uncertain outcome.

Operators must not delete or move retained files based only on an exception.
An offline reconciliation step must verify database references after
transactions settle and take a maintenance/backup window before any deletion.
There is no automatic garbage collector or durable upload reconciliation ledger yet; the read-only audit below identifies candidates. A crash before the database transaction can still leave an unreferenced file.
This does not change the canonical API schema or frontend contract.

## Read-only original storage audit

The local operator CLI can inspect original-upload references and/or evidence
image and article references against explicitly supplied, separate, existing
trusted storage directories. From `apps/api`, set `DATABASE_URL` in the
environment using an appropriately authorized local read-only database role,
then run:

```bash
python -m app.storage_audit --upload-root /path/to/local/uploads --evidence-root /path/to/local/evidence
```

Omit either root to audit only the corresponding store. The database
transaction uses PostgreSQL REPEATABLE READ READ ONLY and projects only
record IDs, storage keys, byte sizes and SHA-256 values (article metadata
fields for source records). For each root, it examines at most 10,000
references, 20,000 directory entries, and 256 MiB of total original bytes,
with a 10 MiB individual-file bound. Output lists aggregate status counts
and at most 1,000 findings, with explicit incomplete/truncated indicators.
Only recognized generated relative storage keys and record UUIDs are emitted;
malformed paths, credentials, claims, captions, titles, private source
metadata or raw original data are never emitted.

Reports distinguish missing, malformed reference, unsafe symlink/nonregular
path, oversized/empty, size/hash mismatch, changed while reading, unreadable,
and existing verified original bytes. Older evidence sources without stored
original metadata are marked unrecorded rather than treated as verified.
This establishes recorded byte integrity, not source truth or image semantics.

Only expected `original/` layouts and known staging patterns are examined.
Generated-looking unreferenced originals and staged files are candidates
for operator review, **not a safe deletion list**. Candidate reporting is
suppressed when reference enumeration is incomplete or malformed paths
could alias originals. The CLI does not delete, quarantine, move,
create, or alter files or database rows. File timestamps can change
independently of the DB snapshot, and the tool is intended for trusted,
quiescent local roots, not a sandbox for concurrent hostile local writers.
Use a maintenance window before later manual remediation, repeat the audit
and independently verify references; back up before any deletion. An
incomplete scan is not a clean bill of health. Exit codes: 0 means no issues
observed within complete scan; 2 means observations require review or a
budget was exhausted; 1 means configuration/scan failed. No automatic GC
or physical repair is included.

Upload validation now checks the explicit 40-million-pixel bound before
image verification/finalization, matching worker preparation. Both the
Pillow warning range (40–80 million pixels) and decompression-bomb error
range reject the upload with HTTP 413, removing the temporary input and
not queuing an investigation. The existing 10 MiB image-byte limit also remains in force. Full decoded-image
validation at worker preparation is a separate control.

The protected investigation POST authenticates before examining the
declared body length. It rejects a malformed or duplicate Content-Length
as a safe 400 and a declared request over 11 MiB as a safe 413, without
consuming the body. The cap includes the multipart envelope, allowing
1 MiB of overhead above the existing 10 MiB image limit (including the
permitted claim and timezone fields). A bounded ASGI receive wrapper also
counts **actual** bytes even for an unknown/chunked or inaccurate declared
length. On overflow it stops forwarding bytes to the multipart parser,
closes partially spooled files through the parser's error path, and returns
the same generic 413 error before database access or original persistence.
Authentication failure still returns 401 before reading the body. These
are application-layer admission controls, not global memory guarantees;
configure the reverse proxy and HTTP server for connection limits, request
header/size limits, timeouts and rate/concurrency limits before public use.
No shared schema or frontend change. A standalone synthetic private
Uvicorn check is available via `python scripts/smoke_request_limit.py`.

## Image decoder admission and dependency floors (2026-12-31)

The upload contract permits PNG, JPEG, and WebP. Checking the decoded format
after `Image.open()` was too late to prevent unrelated Pillow plugins from
being entered during format identification. A benign 8×8 BMP, presented as a
PNG filename, demonstrated this on the prior storage implementation: the
actual BMP plugin was reached once before the request received 415. No
malicious samples or exploit code are needed to verify this gap.

Upload storage, worker preparation, manifest validation/metadata, stored
evidence snapshots and CLIP path input now pass the shared PNG/JPEG/WebP
allowlist into Pillow before identification. Validation still checks exact
bytes / metadata where applicable, and pixel limits are checked before
explicit verification or conversion. Unsupported format rejection and
original-file preservation are unchanged when valid. Trusted, in-memory
decoded images continue to work for CLIP. The separate offline benchmark
decoders are not production entry points.

The prior Pillow upper bound (<12) excluded the maintained release with
security corrections. New dependency floors deliberately require:

- Pillow >=13.0.0,<14.0: [13.0.0 release](https://github.com/python-pillow/Pillow/releases/tag/13.0.0),
  including fixes after 11.x (e.g. [GHSA-78g4-xqwv-q3g8](https://github.com/python-pillow/Pillow/security/advisories/GHSA-78g4-xqwv-q3g8);
  [GHSA-pwv6-vv43-88gr](https://github.com/python-pillow/Pillow/security/advisories/GHSA-pwv6-vv43-88gr)).
  The allowlist is defense in depth, not a replacement for updating dependencies.
- python-multipart >=0.0.31,<1.0: includes the fixes for
  [unbounded part headers](https://github.com/Kludex/python-multipart/security/advisories/GHSA-pp6c-gr5w-3c5g),
  [query-string parsing](https://github.com/Kludex/python-multipart/security/advisories/GHSA-5rvq-cxj2-64vf)
  and [negative length in direct parse_form](https://github.com/Kludex/python-multipart/security/advisories/GHSA-v9pg-7xvm-68hf).
- Starlette >=1.11.0,<2.0: includes
  [form field bounds](https://github.com/Kludex/starlette/security/advisories/GHSA-82w8-qh3p-5jfq)
  and the Dec 2026 [multipart charset decoding fix](https://github.com/Kludex/starlette/security/advisories/GHSA-g2cf-gvmv-xqv6).
  FastAPI resolves a compatible Starlette; the explicit floor prevents an
  older transitive selection. The existing authentication and byte admission
  guard remains active.

Fresh Python 3.12 resolution installed Pillow 13.0.0, python-multipart
0.0.37, Starlette 1.11.2, FastAPI 0.170.8, ImageHash 4.3.2; `pip check`
found no broken requirements. This is a targeted dependency/admission
hardening step, not a claim of a full package vulnerability audit. A
production deployment still needs pinned artifact resolution, ongoing
advisory review, network/rate/concurrency controls, actual container and
Windows testing, and real-model regression. No paid API calls.

Verification: eight added tests (five unsupported plugin-entry checks and
three accepted format checks), 39 focused tests, and 656 full isolated
backend regression passes with four standard real-model skips on fresh
PostgreSQL 16/pgvector. Compose configurations, separate default signed
API/worker smoke and the quiesced synthetic recovery drill passed. The
separate private actual HTTP request-limit smoke still returned 413 before
the declared oversized body or terminal chunk, without creating an original
storage directory. No malicious payload was executed and no model weights,
user data or external APIs were involved.
