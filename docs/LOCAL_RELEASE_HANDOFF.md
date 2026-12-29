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

## Follow-up checkpoint (2026-12-29 morning)

The next fresh migration head is `0007_text_search_consent`; full regression
now passes **388 tests** with both pinned real NLI models. Text discovery is
blocked without exact per-investigation claim/provider authorization, including
after revocation or claim edits. This is an operator-only testing flow; the
frontend consent field and atomic user authorization still require contract
coordination. See `docs/WEB_DISCOVERY.md`.

A FEVER/ANLI-trained candidate improved prior validation accuracy from 55.7%
to 68.7% and scored 67.0% on 300 new held-out examples. Its frozen strict
rule admitted 13/300 correct with no observed false decisive proposal, but
only 4.3% coverage. Neither the model nor threshold is approved for public
decisions; no live provider or deployment was introduced.

## Public evidence demonstration

The optional free-source path uses no-key Wikimedia search with provider-specific
claim consent, fixed revision URLs and source-byte/attribution checks. The
actual public report remains `insufficient_evidence`; no new verdict type or
frontend contract field was added.

The reproducible offline public-evidence smoke uses the pinned NASA
`as11-40-5927.jpg` preview from `evals/benchmarks/nasa_apollo_v1.json`,
a captured [Lunar Module Eagle revision](https://en.wikipedia.org/w/index.php?oldid=1370208767)
from Wikimedia's revision HTML endpoint (105,807 bytes, SHA-256
`dd01a8efd7fd4a8efe2d90bde686d6c2bb6c1832bb0b96365f270bd62ca9bb3f`;
article text attribution to Wikipedia contributors, CC BY-SA 4.0 with
applicable exceptions), and the same hash-pinned CLIP and offline xsmall NLI
models. No article or image bytes are committed. Use a newly migrated empty,
loopback-only `context_smoke_*` database, new work directory, and from
`apps/api` run:

```bash
python tests/public_evidence_worker_smoke.py \
 --manifest ../../evals/benchmarks/nasa_apollo_v1.json \
 --image-root ../../data/benchmarks/nasa-apollo/images \
 --wiki-html /path/to/pinned-revision-capture.html \
 --model-cache ../../models/clip-cache \
 --nli-model ../../models/nli_deberta_xsmall \
 --work-dir /path/to/new/results --confirm-disposable
```

A separate explicit live mode replaces `--wiki-html` with
`--live-wikimedia --confirm-public-demo-query`. The script only sends its
built-in public query "Lunar Module Eagle", not the user's claim or upload,
and requests one result. It creates a queued investigation via the API,
records the provider-specific consent, claims the job, uses real text/image
embeddings and local NLI, persists original source bytes and the report,
then reads it back through the API. The database and matching private
storage remain together for inspection and must be discarded together.
Do not run against production or any shared/occupied database.

Measured 2026-12-29 morning: the offline captured-revision run and separate
actual live provider run both completed with two citations, the NASA archive
and the linked Wikimedia revision. The actual live run retrieved revision
`1370208767`, verified the stored original article hash, confirmed NASA
evidence image bytes matched the uploaded archive preview, created 32
real CLIP cache rows, and persisted a real local NLI assessment. Public
verdict remained `insufficient_evidence`. No private user query or paid
provider was used. Generic direct DNS fetch could not resolve Wikimedia in
the cloud test environment; the final fixed-host revision transport
(with exact path and matching HTTPS response metadata) successfully used
the environment's configured network path, without changing the general
DNS-validated arbitrary-web fetch policy. Both model executions were local.
Full fresh PostgreSQL regression at migration `0007_text_search_consent`:
**411 passed**, two existing jsonschema warnings. The CLIP tokenizer
reported a long untruncated input during pre-segmentation; individual
segments were checked against its token budget before inference.
This is a working narrow evidence-discovery workflow, not a factual-accuracy
or load benchmark, nor a public production deployment.
