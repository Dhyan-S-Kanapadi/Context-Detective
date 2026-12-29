# Context Detective local backend release handoff

Status: **review candidate, not ready for a public production launch**.
This checkpoint is a sequence of backend commits atop upstream
`523fbb8947cfeeda4700f38a10634588506ad46e` on the retrieval-segment-crowding
branch. It does not change the teammate-owned frontend or the shared
canonical OpenAPI response schema. Review the changes on a separate branch;
do not apply onto an unverified or dirty checkout.

## Verified local results

- Fresh PostgreSQL 16.2/pgvector migrated from empty to
  `0006_image_search_consent`; **378 tests passed**, including actual
  signed-token verification, owner-scoped PostgreSQL create/replay/list/get,
  storage integrity and both pinned local NLI models. Two preexisting
  jsonschema deprecation warnings remain.
- Actual CPU CLIP image-only retrieval on the 12-image NASA development
  corpus and separate 12-image Apollo 14/16 mission holdout retrieved the
  correct archive reference at rank one in all cases. On the independent
  holdout, the frozen development-only similarity floor admitted 7/12 known
  matches and made zero matches on 12 simulated absent-target cases. These
  small purposive samples do **not** establish general accuracy or origin
  authentication. The experimental threshold is not used at runtime.
- Offline text entailment is a diagnostic only. The xsmall model's first
  90-example VitaminC diagnostic got 49/90 correct; a margin rule tuned
  only on separate validation admitted a wrong confident result on the
  independent 150-case holdout. A larger base candidate also failed
  validation. Neither model nor threshold is eligible to make decisive
  factual or visual verdicts.
- Local signed JWT authentication validates the dedicated trusted access
  token profile, key rotation and verified issuer/subject owner isolation.
  No actual external identity provider has been chosen or configured.
- An actual loopback-only Uvicorn API process plus separate worker process
  ran against a different freshly migrated disposable PostgreSQL database
  with synthetic inputs and a newly generated local RSA test key. Health
  returned 200; unauthenticated malformed upload returned 401; two users
  submitted independently with the same idempotency key, same-user replay
  returned the original investigation, cross-owner reads returned 404,
  both original image byte sequences matched storage, and both jobs reached
  the safe default `pipeline_not_implemented` failure state with no fabricated
  report. All external providers were disabled. Processes were stopped.
  This verifies a real process boundary and fail-safe behavior, not the
  advanced model pipeline or a deployed environment.

## Repeat the process smoke

Use an isolated loopback PostgreSQL instance with pgvector and a **new,
empty, disposable** database named `context_smoke_<unique suffix>`.
Never point this command at a shared database, and don't allow other
processes to use it. Migrate it through Alembic head first. Install the
API and its dev dependencies; no CLIP or NLI download is needed for this
specific smoke. Set `DATABASE_URL` to the disposable database, then from
`apps/api`:

```bash
python tests/production_process_smoke.py \
  --work-dir /path/to/new/isolated/smoke-results --confirm-disposable
```

The script requires explicit confirmation, a loopback database with the
dedicated test prefix, and no existing investigation, job, upload,
evidence-source or embedding-cache rows. It writes only synthetic
investigations, images, a public test key file and logs to the specified
new directory/database, never saves the ephemeral private key, and stops
its own API and worker processes. Both the database and matching original
files remain for inspection; discard the two together when done.
It deliberately disables stored retrieval, web/image discovery, context
reports and NLI. A clean smoke is not a successful fact check.

## Launch gates, in order

1. **Review/integrate the backend branch** with the repository owner and
   frontend teammate, keeping a clean base and reviewing the complete
   diff. Run the fresh DB suite again on the integration branch.
2. **Choose the identity provider and authorization contract.** The
   backend adapter supports deliberately narrow RS256 user-delegated
   access tokens with dedicated audience and scope. Confirm the chosen
   provider supports explicit access-token type, stable subject, token
   lifetime, audience/scope and trusted signing keys. Configure a real
   issuer and complete frontend sign-in/token flow. Test real users,
   expiration, key rotation and cross-owner isolation; never enable the
   shared local login outside explicit development/test.
3. **Decide the first release's product scope.** A conservative evidence
   discovery/abstention beta is defensible if the UI communicates its
   limitations. An automatic true/false fact checker is not ready. It
   needs task-specific independently labeled evidence, factual/image/date/
   location checks, broader cross-domain open-set positives and negatives,
   calibration and unseen holdout evaluation, measurable acceptance/error
   criteria, and review of ambiguous/conflicting cases. Do not tune on
   the reported holdouts or convert similarity into proof.
4. **Finish real retrieval and provider integration.** Model assets are
   opt-in and not shipped in Git, and Docker Compose is a local development
   configuration. Reproduce pinned CLIP/ONNX assets, durable evidence
   ingestion, real authorized provider tests with approved cost/privacy
   constraints, and frontend consent/revocation/error/report flows. An
   image search must never implicitly publish a private upload.
5. **Create and verify deployment infrastructure only after approval.**
   Define reproducible locked dependencies and image digests, non-root
   containers, separate API and worker roles, private PostgreSQL with
   pgvector and backups, durable originals shared by worker/API, secret
   handling, migrations as a separately controlled step, liveness plus
   readiness, TLS and ingress request-size/rate limits, restricted network
   egress, CORS as agreed with frontend, observability and alerting.
   Cloud cost estimates and actual AWS resources require a separate
   decision; no cloud services have been provisioned by this checkpoint.
6. **Operate safely.** Run real cold/warm latency and capacity tests,
   tenant-boundary and threat-model review, retention/consent lifecycle,
   backup restoration and recovery drills. Storage audit is read-only;
   quarantine/deletion and automatic reconciliation remain separate
   pending design. No public promotion until issues are resolved and
   no decisive verdicts until validation criteria are actually met.

See `docs/API_SAFETY.md`, `docs/VERIFICATION.md`, and
`docs/VISUAL_RETRIEVAL_BENCHMARK.md` for exact configuration, measured
results and limitations. No publication, merge or remote deployment was
performed.
