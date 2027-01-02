# Cost-aware paid verifier evaluation

Decision (2026-12-29): paid inference is allowed as a candidate for
production-quality verification, but select on measured evidence quality,
latency and cost, not provider popularity or lowest headline token rate. No
provider is selected, no API key or billing is configured, and no call was
made. Existing public verdicts remain abstaining. Do not send private claim,
OCR, image or owner identifiers to an external verifier without a separate
explicit authorization boundary. Current provider protocol prohibits network
calls; this exercise is evaluation-only and does not change that protocol.

## Pricing snapshot (USD, December 29, 2026)

Official list rates, uncached synchronous standard requests at short context.
For DeepSeek use peak pricing even outside the peak interval; no discount,
free credits or cache hits assumed. Input/output include all billable tokens
(including thinking in output where charged). Snapshot sources:
[OpenAI pricing](https://developers.openai.com/api/docs/pricing),
[Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing),
[DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing/).

| Candidate | USD / million input | USD / million output | 1,000 calls | 200 calls |
|---|---:|---:|---:|---:|
| GPT-6 Luna | 0.10 | 0.50 | 0.90 | 0.18 |
| DeepSeek Flash (peak) | 0.30 | 1.20 | 2.40 | 0.48 |
| Gemini 3.5 Flash-Lite | 0.30 | 2.50 | 3.70 | 0.74 |
| GPT-6.1 Terra | 1.00 | 5.00 | 9.00 | 1.80 |
| Gemini Hydrogen | 1.50 | 7.50 | 13.50 | 2.70 |

Illustration assumes 4,000 billable input and 1,000 billable output tokens
per call; nothing about the actual tokenizer or routing rate has yet been
measured. A selective path of 200 calls per 1,000 investigations is a
scenario, **not** a measured escalation rate. Local CPU/DB/storage,
search, egress, tax, FX, automatic retries, provider cache writes, thinking,
additional image tokens outside the example and separate tool charges can
change cost. For example, Gemini developer API search beyond its included
quota is listed at $14/1,000 individual searches; DeepSeek direct search and
fetch separately list $0.75/1,000 successful calls each. Keep search and
verification separate so source bytes, revision and citations stay verifiable.
Disable tools and caching writes for paid benchmark requests where supported.
Recheck rates, availability, exact model revision, terms and token limits at
execution; pricing aliases can change. The Google pricing page distinguishes
free-tier product-improvement use from paid-tier treatment; verify each
provider's data handling, retention, region, and commercial conditions before
any real private workload. Public benchmark text only during evaluation.

## Local evaluator budget protocol

```bash
cd apps/api
python -m app.verification_cost --input-tokens 4000 --output-tokens 1000 \
  --investigations 1000 --paid-calls 200
python -m unittest discover -s tests -p test_verification_cost.py -v
```

The offline planner and sequential budget ledger use integer nano-USD values,
reserve worst-case estimated uncached tokens before an attempt, reject calls
above the planned budget/attempt limit, reconcile verified actual token usage,
halt and retain the reservation if outcome or usage is unknown, and halt on an
overrun rather than issuing retries. This **is not a hard vendor billing cap**:
the caller must establish actual provider-specific billable ceilings and
control retries, tool usage, caching, model identity and subscription/project
limits before sending. It is not yet durable, multi-worker or a runtime
enforcement mechanism. Actual regression: ten local unit tests passed and
the CLI produced the table values without any network request.

## Frozen comparative protocol before provider activation

1. Compare cheapest candidate (Luna) with Flash-Lite and/or DeepSeek Flash
   only if availability/terms permit. Evaluate a stronger candidate such as
   Terra on the same cases, not by comparing unrelated benchmark marketing.
   Use same evidence snapshots and identical text-only request schema; no
   free-form internet search, tool calls or external knowledge claims.
2. Use the existing SciFact gold-oracle and insufficient-cited diagnostics
   as public development checks (no private data); add independent,
   preregistered split holding back claims and source groups, retrieved
   distractors, contradictory evidence, paraphrase and missing-source
   cases. Public SciFact may overlap provider training. Do not tune
   thresholds on dev/holdout test results already reported.
3. Require exact stored excerpt IDs/spans and label compatibility through
   the existing deterministic grounding gate. Treat excerpts as data,
   reject unknown/forged references, and don't infer date, location, or
   image authenticity from text. Record rejected, unknown, conflicting,
   wrong and failed proposals separately. No external public verdict.
4. Measure correct decisive proposals, wrong decisive proposals, unknown
   overclaims, abstention coverage, per-case latency p50/p95, exact billed
   uncached/cached input and output/reasoning, and cost per correctly
   grounded decisive proposal. Include no-response calls and charge
   uncertainty; avoid treating zero paid cost as proof that local hosting
   is free. Capture actual billable usage from provider metadata only.
5. Select the cheapest model that satisfies a predeclared quality gate at
   meaningful coverage and measured cost. Compare all-paid and selective
   escalation on identical evidence, including false negatives passed by
   the routing policy. Don't escalate absent relevant evidence simply to
   obtain a verdict. If quality fails, abstain; use a stronger model only
   where the measured improvement justifies cost.

Start with one bounded public-only pilot after verifying provider-specific
usage/budget controls and user-approved actual spend; no automatic retries
on unknown billing outcome. Require durable reservation accounting,
per-owner and global quotas, authorization for provider disclosure, and
review before production runtime wiring. No keys, provider selection,
charges or deployment in this checkpoint.

## Mocked Responses-wire pilot (December 30, 2026)

A candidate pilot now has a bounded public-only corpus and an executable
offline wire rehearsal, not a live provider integration. References used:
[Responses create](https://developers.openai.com/api/reference/resources/responses/methods/create),
[input token count](https://developers.openai.com/api/reference/resources/responses/subresources/input_tokens/methods/count),
[structured text outputs](https://developers.openai.com/api/docs/guides/structured-outputs),
[cache billing and explicit breakpoint mode](https://developers.openai.com/api/docs/guides/prompt-caching),
[Luna](https://developers.openai.com/api/docs/models/gpt-6-luna),
[Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra).
Both model aliases are documented; this does not establish account access,
stable snapshots, retention configuration or relative accuracy.

```bash
cd apps/api
python -m app.paid_verifier_pilot --archive ../../data/benchmarks/scifact/official-data.tar.gz --mock
```

The CLI accepts only the verified public archive; it deterministically
selects 10 gold supports, 10 gold contradicts, and 20 cited-insufficient
cases from the previously evaluated dev cohorts, at most three excerpts.
No private uploaded text and no user-selected dataset. This is a small
development diagnostic, not an independent holdout. Sample order, local
expected labels and payload digest are frozen:
`88bffe6213451e497fb5d7dabe6d6661ffed2e9de6617e68ec763ac204bea567`.
The mock request contains only claim and ephemeral evidence ID/excerpt,
never case labels, source URLs, owner data, images, OCR or upload hashes.
Read-only exact quote grounding reuses the existing gate; all other
aspects are populated locally as unknown. No public verdict changes.

The candidate wire format uses a structured claim-only JSON schema,
small bounded text inputs, low reasoning effort, no tools, disabled
truncation, foreground nonstreaming standard-tier requests, no response
storage and explicit prompt-cache mode without breakpoints. This last
setting is material: ordinary cache writes can cost more than uncached
input. The mock rehearses the documented token-count and responses
endpoints. It reserves the full estimated 4,096 input + 4,096 output
(includes reasoning) token budget before even preflight. Limit request
and response bytes, reject bad preflight count, malformed/duplicate JSON,
unknown price tier/model, unexpected cache/potential tool charges and
unverified token totals. Known usage is settled even on an unusable
model response; token overruns are counted and halt, unknown billing
retains the reservation and halts. No automatic retries. Negative tests
cover timeouts, cache writes, unsupported model/tier, overrun, no budget,
forged citations and refusals. The module requires an exact
`httpx.MockTransport`; it never accepts a live transport, credentials,
environment proxies or orders a real API request.

For 40 calls per candidate, the conservative **text generation estimate**
at the prior verified rates, assuming no cache writes, normal region and
standard tier, is Luna $0.098304 and Terra $0.98304, combined $1.081344.
The proposed pilot budget is **up to US$2 for all 80 public-only calls**
subject to user authorization, actual account availability, current
token-count endpoint charge/behavior, provider billing configuration,
rates and taxes. This is not a real invoice or guaranteed vendor hard
cap, and does not include any preflight charge if applicable. Before a
live pilot, confirm preflight pricing, actual output/token accounting,
data terms, account/project restrictions and exact model availability;
do not activate a real transport based solely on the mock test. No
new billing account or credential lookup/creation is needed for the
mock. A real pilot must have separate scope/approval and should stop
on first unknown billing or protocol discrepancy.

Actual offline CLI ran the same 40 official cases for each candidate
(80 mocked generation requests plus 80 mocked preflights). Every canned
answer was inconclusive by construction; no cost, quality, tokenization,
or provider availability measured. Illustrative simulated spend
$0.0108/$0.108, not measured prices or invoices; no actual paid calls.
33 focused tests (23 new wire/protocol tests + 10 existing ledger
tests) passed. Actual full isolated validation: 604 passes, four standard
model skips, three regression dependency warnings plus retained recovery
stderr warning. Real signed API/worker process smoke, Compose rendering
and synthetic paired recovery passed. No runtime or shared contract wiring.

## Durable local pilot budget journal

The previously mocked sequential ledger was process memory only. The
new optional local SQLite journal reserves a request before the mock
preflight or generation. Use a **new** file in a private local directory:

```bash
mkdir -m 700 ./pilot-journal
python -m app.paid_verifier_pilot --archive ../../data/benchmarks/scifact/official-data.tar.gz \
  --mock --ledger ./pilot-journal/pilot.sqlite
```

Keep a single protected journal for the entire authorized pilot. The
library refuses to create over an existing path, open a missing
journal, or use a nonprivate file/directory. It pins the public case
digest, dated price snapshot, total budget and attempt ceiling. Each
exact request digest (including candidate model) is unique; a private
reservation nonce and committed transaction are required for settlement.
No raw claim, evidence, output, key or real billing record is stored.
SQLite `BEGIN IMMEDIATE`, synchronous FULL, and a one-active-attempt
unique constraint serialize admission across independent local
connections. The reserved amount is committed before the request
caller can proceed. No network retry or budget reset is implemented.

If a process stops after reservation and before settlement, the pending
entry remains and blocks all later requests, even a different case.
Unknown usage is explicitly marked uncertain and remains reserved.
Known usage above bounds is recorded and halts the pilot; a valid
settlement is single-use. A process that loses commit acknowledgment
must not dispatch after reservation or retry after settlement; a
separate live integration would need explicit reconciliation with a
provider's billing records. No automatic release of pending/uncertain
records is provided.

Actual 14 new focused tests include an eight-way concurrent admission
race across independent SQLite connections (one reservation), a real
separate Python process exiting with code 73 after committing a
reservation (reopened journal preserves it and rejects both duplicate
and different requests), invalid usage/overrun, forged reservation,
snapshot mismatch, no overwrite/recreation, and mock wire integration.
The actual 40-case × two-model mock CLI persisted all 80 reservations
and settlements in one ledger; reopen verified 80 settled, zero pending,
zero reserved, simulated spend 118,800,000 nano-USD (USD 0.1188),
SQLite integrity_check ok. The budget recorded 1,081,344,000 nano-USD
(USD 1.081344) at the planning rates. This is mock accounting, not
actual billing, real model quality, or a production quota.

Limitations: assumes a trusted host, private local filesystem and
one retained ledger; it does not prevent deletion/restoration or
creation of another ledger by an operator. No distributed quota,
provider invoice reconciliation, power-loss testing, real transport,
credentials, private-data disclosure or public verdict change.

Actual full isolated validator: **618 passed, four standard real-model
skips**, three dependency warnings and separately retained recovery
warning. Signed API/worker process smoke, Compose rendering and synthetic
paired recovery passed. No Docker container or live billing test.
