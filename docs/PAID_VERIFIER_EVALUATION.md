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
