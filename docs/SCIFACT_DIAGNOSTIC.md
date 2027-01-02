# SciFact evidence quality diagnostic

This is a public scientific-text benchmark, not an evaluation of image authenticity,
source trust, misinformation in general, or a production verdict. No runtime
retrieval/verifier behavior, API contract, or public verdict changes.

## Reproducible input

Use the official [SciFact repository](https://github.com/allenai/scifact) for
Wadden et al., *Fact or Fiction: Verifying Scientific Claims* (EMNLP 2020).
The authors' [download script](https://github.com/allenai/scifact/blob/master/script/download-data.sh)
identifies `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`.
Claims/annotations are CC BY 4.0; abstract database is ODC-By 1.0, per
[SciFact's license](https://github.com/allenai/scifact/blob/master/LICENSE.md).
Keep the archive under the ignored `data/` directory; do not commit it.
The mutable `latest` URL is not a version pin; the locally downloaded archive
is pinned by SHA-256 `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`.
The loader checks the exact digest and bounded member lengths/digests before
parsing the 5,183 abstracts, 809 training claims or 300 labeled development claims.
No filesystem archive extraction or hidden test set is used.

## Lexical retrieval component

The diagnostic seeds only a new, explicitly confirmed, empty loopback PostgreSQL
benchmark database (`context_benchmark_scifact_<unique>`), in one transaction
that always rolls back. It uses the repository's actual passage chunker and
stored `retrieve_evidence` implementation for parity checks. There are no embedding/cache rows;
the required query vector is an unused fixed placeholder, not an embedding
model result. In this diagnostic, source rows are owner-private, artificial
`example.invalid` URLs are only identifiers, and no originals are imported.
Do not use the database as a fact-checking knowledge base.

Baseline: the production strict conjunction of PostgreSQL-normalized claim
terms. Candidate (evaluation only): preserve every nonempty strict result;
when the strict search yields zero records, attempt a disjunction of the same
normalized terms with the same lexical rank function, requiring at least two
lexemes. No query operators enter from raw claim text and no gold labels are
passed to either search. Metrics deduplicate source IDs within the top 1/5/10
retrieved **records**, report any annotated source hit, macro source recall and
MRR. Unannotated claims are excluded rather than treated as negative document
labels. The development subset is a fixed hashed selection of 100 of 505
annotated training claims; the labeled dev split contains 188 annotated claims.
There are no exact claim ID or normalized text overlaps between these sets;
29 gold source documents overlap (both use the same fixed corpus). This is
not an unseen-document split or an evaluation of hybrid ranking. To avoid
re-parsing all abstract text for hundreds of queries, the benchmark computes
the same PostgreSQL tsvectors once into a transaction-local indexed temporary
table and uses the same rank and tie order. The first three queries of each
split compare both cached rankings to the original runtime strict query and
the experimental uncached query; mismatch fails the run. The temporary table
is rolled back. An initial uncached full run was interrupted because it was
slow and produced no metrics. No production query latency, index deployment or hybrid model
quality is claimed.

From `apps/api`, with a fresh migrated disposable PostgreSQL database and URL:

```bash
python -m app.scifact_retrieval_benchmark \
  --archive ../../data/benchmarks/scifact/official-data.tar.gz \
  --split train --confirm-disposable
python -m app.scifact_retrieval_benchmark \
  --archive ../../data/benchmarks/scifact/official-data.tar.gz \
  --split dev --confirm-disposable
```

### Actual Dec 29, 2026 retrieval results

5,183 abstracts produced 9,883 passages using the current chunker. The
predeclared exact-ranking parity checks passed on all three training and all
three development queries for both strict and relaxed lexical paths. Both
benchmark runs rolled back their corpus and temporary index; the fresh
private PostgreSQL server stopped. Results (annotated claims with at least one
gold document retrieved, within the indicated record budget):

| Split | Policy | Top 1 | Top 5 | Top 10 | Macro recall@10 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|
| Training subset (100) | Strict | 11 | 11 | 11 | 10.33% | 0.110 |
| Training subset (100) | Zero-hit OR fallback | 45 | 67 | 76 | 72.50% | 0.545 |
| Official dev (188) | Strict | 14 | 14 | 14 | 7.09% | 0.074 |
| Official dev (188) | Zero-hit OR fallback | 73 | 125 | 138 | 71.76% | 0.505 |

Strict retrieval returned no records for 88/100 training and 174/188 dev
claims; the fallback returned at least one record for every annotated claim.
That does **not** establish candidate precision for claims without annotated
evidence: the more permissive match can retrieve irrelevant text. Do not use
this result to claim accuracy of full hybrid CLIP ranking or the correctness
of a verdict. The experimental policy is intentionally not enabled in the
runtime. Next compare it with real hybrid ranking on labeled data, including
negative/distractor cases, before considering a runtime change. No threshold
was selected on the official dev split.

## Existing text proposal gate with oracle evidence

The separate oracle diagnostic supplies the existing pinned offline NLI model
and proposal/grounding gate with annotated rationales, rather than retrieved
passages. One complete fitting rationale is chosen per annotated document
(first in the published annotation order; no clipping or model-based choices),
with document-level support/contradiction labels combined at claim level.
Unannotated cases are excluded, so **no unknown-class overclaim rate** can be
estimated. No threshold is calibrated on this labeled development split.

```bash
python -m app.scifact_oracle_nli \
  --archive ../../data/benchmarks/scifact/official-data.tar.gz \
  --model-directory ../../models/nli_deberta_xsmall
```

Actual Dec 29, 2026 run: the official pinned xsmall ONNX model successfully
re-downloaded (87,377,068 bytes; SHA-256
`21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337`),
with unchanged verified tokenizer/config. Eight actual local NLI tests passed,
including both previously skipped real model tests. A separate real-model
PostgreSQL focused suite passed 29 tests including the actual worker proposal,
benchmark guards and synthetic fallback owner-isolation checks. On the SciFact dev oracle
sample: 186 evaluated (112 without annotated rationales, 2 over the excerpt
budget excluded). 69 correct (37.1%), 85 non-unknown proposals (45.7% coverage),
69/85 correct among non-unknown proposals (81.2%); 16 wrong non-unknown
proposals, 101 unknown predictions, no provider/grounding failures.

| Gold | Supports | Contradicts | Conflicting | Unknown |
|---|---:|---:|---:|---:|
| Supports (123) | 36 | 11 | 1 | 75 |
| Contradicts (63) | 4 | 33 | 0 | 26 |

Even when annotated evidence is supplied, this model makes incorrect decisive
text proposals. Do not promote its output or tune on this dev result. The
public report remains abstaining. Stronger task-specific candidate validation
should follow; SciFact's public dev set does not establish an untouched hidden
test set or absence of model-training contamination.

Final isolated backend validator with recovery flag: 543 passed, four
explicit real-model skips (the release validator intentionally ignores model
variables), two existing warnings, process and synthetic recovery smoke passed.
A separate earlier 29-test focused run included actual restored NLI against
PostgreSQL. The concurrent initial regression exposed a test-only race where
a worker marker existed before its contents were written; atomically publishing
the marker removed that race without weakening lifecycle assertions. No runtime
worker code was modified.

## Task-specific FEVER candidate comparison (Dec 29, 2026)

The experimental `--provider fever` CLI option adapts the existing pinned
`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` model (see
[VERIFICATION.md](VERIFICATION.md) for license, revision and seven exact
artifact hashes) to the **same** proposal aggregator and citation grounding
gate as the xsmall baseline. It remains evaluation-only. All seven safe
local files, including the 368,877,646-byte safetensors artifact, were
re-downloaded and verified. CPU-only PyTorch 2.7.1, Transformers 4.57.3 and
SentencePiece 0.2.1 were installed in the private evaluation environment.
No model data, corpus or inference credentials are committed.

Run both with the identical archive and model directories from `apps/api`:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m app.scifact_oracle_nli --archive ../../data/benchmarks/scifact/official-data.tar.gz \
  --model-directory ../../models/nli_deberta_xsmall --provider xsmall
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m app.scifact_oracle_nli --archive ../../data/benchmarks/scifact/official-data.tar.gz \
  --model-directory ../../models/fever_deberta --provider fever
```

Actual runs, both on the same 186-case official dev oracle set (canonical
case SHA-256 `075718cdb84eb881f5ca4d06a5c6feb869fa9bb55e6ccb2eb7f27d702c263dd9`,
112 unannotated and two over-budget examples excluded):

| Model | Correct / 186 | Unknown | Incorrect non-unknown | Non-unknown correct | Local CPU latency p50/p95 |
|---|---:|---:|---:|---:|---:|
| xsmall | 69 (37.1%) | 101 | 16 | 69/85 (81.2%) | 72/212 ms |
| FEVER/ANLI candidate | 81 (43.5%) | 94 | 11 | 81/92 (88.0%) | 447/966 ms |

Both returned zero rejected/unavailable assessments. Candidate confusion:
gold support (123): 44 support, 6 contradict, 1 conflicting, 72 unknown;
gold contradiction (63): 37 contradict, 4 support, 22 unknown. The improvement
is real on this supplied-evidence diagnostic, but the candidate is slower,
gets fewer than half of all cases correct, and makes 11 incorrect non-unknown
proposals. There are no labeled unknown examples in this subset. No inference
threshold was fitted, no model was promoted to runtime, and no public factual
or image verdict was qualified. A predeclared evaluation on representative
and unknown/negative retrieved evidence is required before runtime
consideration, alongside full hybrid retrieval and latency validation.

Final isolated release validator with the recovery drill: 547 passed, four
explicit real-model skips, two existing warnings; actual separate API/worker
process smoke, Compose rendering and synthetic recovery passed. The candidate
inference results above are from separately executed real CPU-model runs,
not the standard offline regression.

## Cited abstracts without annotated evidence

The official [SciFact data documentation](https://github.com/allenai/scifact/blob/master/doc/data.md)
describes cited abstracts without annotated evidence as abstracts in which the
annotators found no evidence for the claim. Use only the 112 dev claims with
an empty evidence mapping, and only the abstracts explicitly cited for those
claims. This does not assume that every unrelated document is irrelevant or
that the claim itself is false. It evaluates abstention relative to supplied
text and the published annotation, which can be incomplete.

Before running either model, freeze the selection rule: for each cited document
(in ascending unique document-ID order), choose the complete sentence of at
most 600 characters with greatest unique case-folded Unicode word overlap
with the claim; ties favor original sentence order. No text truncation,
predictions, model score, or label-dependent ranking. Deduplicate normalized
selected sentences, skip a case if any cited document has no fitting sentence
or there are more than 20 unique cited documents, fail closed for missing
corpus references. Both providers receive exactly the same inputs and
unchanged proposal and citation grounding rules. Do not tune on these
development results. This is a sentence-level diagnostic, not a whole-abstract,
retrieved-distractor or end-to-end factual accuracy measurement.

The verified archive yielded 112 cases with 113 selected sentences,
all disjoint by claim ID from the 186-case gold-rationale oracle. No negative
case was omitted; 188 annotated claims were excluded from this cohort.
Canonical dataset SHA-256:
`a05f4272958afbf73868dfba6dfb9da2962289c5b590690fec4d2314189a4fdd`.

Run both commands in the previous section with the extra
`--cohort insufficient` argument. The default remains `--cohort gold`
and does not change the prior benchmark.

Actual Dec 29, 2026 paired CPU runs, after restoring and verifying the pinned
archive and both model artifact sets in a fresh cloud workspace:

| Model | Correct unknown / 112 | Wrong support | Wrong contradiction | Wrong conflicting | Non-unknown rate | Latency p50/p95 |
|---|---:|---:|---:|---:|---:|---:|
| xsmall | 81 | 3 | 28 | 0 | 31/112 (27.7%) | 70/152 ms |
| FEVER/ANLI | 98 | 1 | 13 | 0 | 14/112 (12.5%) | 421/1096 ms |

Neither model had a failed assessment. The FEVER candidate abstained more
appropriately on this labeled insufficient-evidence cohort, but still proposed
support or contradiction in 14 cases where the expected result was unknown.
The improvement complements the separate provided-gold diagnostic; these
cohorts are not a representative production class mix, neither establishes
claim truth, and the public dev set could overlap training data. No model
or threshold is promoted. Public reports still abstain. Next evaluate
retrieved distractors along with correct evidence, and measure a predeclared
guard on an independently separated validation/holdout sample rather than
tuning on these dev labels.

Focused regression (actual xsmall model enabled): 41 passed and one
PostgreSQL-only test skipped in the non-DB run. Both separately executed
offline CPU diagnostics used the same canonical case digest and the existing
grounding gate.

Final fresh isolated backend validator with recovery drill: 551 passed,
four explicit standard real-model skips, two preexisting jsonschema warnings.
Actual Compose rendering, signed two-user API/worker process smoke, stopped
worker readiness and synthetic paired backup/restore passed; private
PostgreSQL shutdown was verified. These checks do not imply production
deployment or real-model accuracy.

## Ranked corpus passages with actual text inference

Predeclared evaluation-only policy: hash-order the official dev claim IDs
with seed `scifact-ranked-passage-v1`, select first 40 annotated and 20
unannotated claims without using model scores. Same fixed 5,183-abstract
corpus and existing chunker/lexical rank. Compare strict retrieval with the
zero-hit OR fallback, preserving every nonempty strict ranking. Retrieve
the same top ten ranked passage records; select first three source-distinct
records in their ranked order. Read the exact private benchmark DB rows and
verify passage hashes; use first 600 characters as the current citable
excerpt rule (not necessarily a complete annotated rationale).
The first three cases check exact strict record ranking against the actual
retrieval function, and relaxed source ranking against the uncached
experimental query. All corpus inserts roll back before model inference.
No vector rows, no model-based query selection, no private or live data.

Score identical inputs using each pinned local model and the existing
proposal/grounding gate. The same strict/fallback input within a claim
is assessed once per model. Report separately annotated claims with a gold
source among the three supplied excerpts, annotated claims without one,
and unannotated claims. An annotated source hit is not evidence that its
retrieved excerpt contains the annotated rationale; a proposal agreeing
with the annotation does not prove factual correctness, and disagreement
without a gold hit is not proof the retrieved passage is false. Unknown
annotation on an open corpus is not a gold unknown label. Unannotated
non-unknown proposals are counts, **not** false-positive labels. Empty
retrieval is an honest unknown without a model call. No thresholds tuned,
no held-out or hybrid/visual quality claim, no runtime promotion.

```bash
# Fresh migrated private loopback database only. DATABASE_URL must use
# context_benchmark_scifact_<unique>; this command rolls back all inserts.
cd apps/api
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m app.scifact_retrieved_nli \
  --archive ../../data/benchmarks/scifact/official-data.tar.gz \
  --xsmall-directory ../../models/nli_deberta_xsmall \
  --fever-directory ../../models/fever_deberta --confirm-disposable
```

Actual Dec 30, 2026 run: 60 frozen claims, 5,183 corpus abstracts,
9,883 indexed passages; identical canonical ranked-excerpt input SHA-256
`76993f2cfcb899ce51bcd71f10093f6b1ca1d8fdc795c2a4700b8ea22589bc62`
for both providers. Exact strict passage parity and relaxed source parity
passed on the first three fixed cases. Both policies were scored on the
same inputs; 119 unique claim/context assessments, 60 actual model calls
per provider because 59 strict contexts were empty and the single nonempty
strict context was reused. The private DB transaction rolled back before
inference; verified it remained empty and the private server stopped.

| Retrieval | Cases with nonempty context / 60 | Annotated gold source within supplied 3 / 40 | Gold within top 10 records / 40 |
|---|---:|---:|---:|
| Strict | 1 | 1 | 1 |
| Zero-hit OR fallback | 60 | 21 | 27 |

Fallback proposals compared to published annotations:

| Cohort | Model | Agrees with annotation | Differs from annotation | Unknown |
|---|---|---:|---:|---:|
| Annotated, gold source in excerpts (21) | xsmall | 2 | 10 | 9 |
| Annotated, gold source in excerpts (21) | FEVER | 5 | 5 | 11 |
| Annotated, no gold source in excerpts (19) | xsmall | 7 | 4 | 8 |
| Annotated, no gold source in excerpts (19) | FEVER | 5 | 0 | 14 |
| Unannotated (20) | xsmall | N/A | N/A | 12 |
| Unannotated (20) | FEVER | N/A | N/A | 13 |

Across 40 annotated claims, 9 vs 10 matched annotations, 14 vs 5 differed,
17 vs 25 unknown. Among the unannotated 20, xsmall produced 8 non-unknown
(7 contradict, 1 conflicting), FEVER 7 (4 contradict, 3 support); these
are not measured false positives. Strict 59/60 empty, so the xsmall
baseline was all unknown; FEVER matched one annotated support claim and
abstained on the other 59. Neither had provider/grounding failures.
Nonempty context p50/p95 CPU proposal latency: xsmall 281/459 ms,
FEVER 2012/3126 ms. This is the first actual text-only ranked corpus
retrieval plus pinned-model comparison, not end-to-end image verification.
Evidence quality and retrieval ranking remain material bottlenecks;
the added recall still produces irrelevant or incomplete context, and
even gold document presence does not imply gold rationale. Do not
promote the fallback or either verifier to a decisive public verdict.

Four new focused tests; combined focused run 22 passed and one DB-only skip.
Final fresh isolated validator with recovery: 565 passed, 4 explicit
standard real-model skips, 2 preexisting warnings, real Compose configuration,
signed two-user API/worker smoke, stopped readiness and synthetic restore
passed. Actual pinned models separately executed above.

## BM25 low-cost lexical ranking candidate

Predeclared before scoring: fixed standard BM25 parameters k1=1.2 and
b=0.75, document unit = current stored passage, corpus-only document
frequency, term frequency = count of positions in each PostgreSQL
English-normalized tsvector lexeme. Passage length is the sum of these
frequencies, including normalized stop-word handling; no embedding
model, fees, test-label tuning, or outside corpus. Deduplicate query terms
from `to_tsvector('english', :query)`, require at least two distinct terms
for fallback, score matching passages with positive Robertson IDF, tie
by passage UUID. Keep every nonempty existing strict ranking untouched.
Compare identical strict and zero-hit OR baselines against zero-hit BM25,
on the fixed prior 100 annotated train and all 188 annotated dev claims.
The dev set is already observed and not a hidden holdout. Both baselines
have the same query/source parity checks for their first three cases each.

Measure gold source hits at first record, first three distinct sources
within the top-ten records, and any top-ten record, as well as MRR and
macro source recall. In addition measure exact annotation-text
containment: all complete sentences of any single annotated rationale
from one gold document must occur in a single returned passage's first
600 characters (casefold and whitespace normalization only), at first
three supplied distinct sources or any top-ten record. Gold source hit
does not imply passage support, this deliberately strict containment
metric is not a semantic judgment and may undercount paraphrases or
evidence split across passages. The same actual DB corpus bytes and
excerpt rule apply to all policies. Ranking time includes prior strict
lookup and the BM25 query normalization/index scoring but excludes
initial index construction; private in-memory benchmark only, not
production service latency, memory/scale or retrieval deployment.

```bash
# Fresh migrated private benchmark DB, never customer DB.
cd apps/api
python -m app.scifact_bm25_benchmark --archive ../../data/benchmarks/scifact/official-data.tar.gz --confirm-disposable
```

Actual Dec 30, 2026 benchmark run: 5,183 abstracts / 9,883 stored
passages, 41,943 distinct normalized terms, mean length 75.29 terms;
private index construction 4.71 s. Both exact baseline source rankings
passed parity on the first three fixed queries per split. Transaction
rolled back and the private PostgreSQL server stopped.

| Split | Policy | Top-1 gold | Top-3 supplied gold | Top-10 gold | Top-3 exact rationale | Top-10 exact rationale |
|---|---|---:|---:|---:|---:|---:|
| Train 100 | Strict | 11 | 11 | 11 | 6 | 6 |
| Train 100 | OR fallback | 45 | 61 | 76 | 20 | 30 |
| Train 100 | BM25 fallback | 73 | 86 | 90 | 30 | 41 |
| Dev 188 | Strict | 14 | 14 | 14 | 7 | 7 |
| Dev 188 | OR fallback | 73 | 110 | 138 | 36 | 52 |
| Dev 188 | BM25 fallback | 127 | 156 | 170 | 56 | 79 |

Dev macro gold-source recall@10 improved from 71.76% to 88.96%, MRR
0.505 to 0.760. Dev cached OR p50/p95 122/419 ms versus in-memory BM25
32/68 ms, including strict lookup, excluding index setup and excluding
storage/serving costs; not runtime latency. Train MRR 0.545 to 0.797.
OR and BM25 returned records on all annotated cases. Exact rationale
coverage at three supplied sources remains only 56/188 despite stronger
ranking. This is a promising evaluation candidate, not a runtime promotion:
test the actual verifier with those retrieved excerpts and a frozen
query-aware excerpt selection policy; assess missing/conflicting evidence
and independent data before making any decisive public verdict. No paid
APIs, no dense-vector baseline, no model inference in this benchmark.

Five focused ranker/containment tests passed. Initial full validator had
570 passes, four intentional model skips, but its JSON parser failed
because a real dependency deprecation warning on recovery stderr was
merged into stdout. Fixed separation, retaining warnings and exit checks.
Two new process regression tests cover valid structured stdout with
stderr and rejection of nonzero exit. Fresh final full validator:
572 passes, four intentional model skips, three dependency deprecation
warnings (two jsonschema, one Starlette/httpx); actual Compose config,
signed two-user process smoke, stopped readiness and synthetic paired
restore all passed. The actual recovery warning was retained separately.

## Paired BM25 retrieved-passage verifier diagnostic

The same frozen 60 claims (40 annotated, 20 unannotated), lexical
corpus and passage/600-character prefix bounds were replayed; the
strict and zero-hit OR baseline projection must hash to exactly
`76993f2cfcb899ce51bcd71f10093f6b1ca1d8fdc795c2a4700b8ea22589bc62`
before any model inference. A third policy preserves nonempty strict
ranking and uses the fixed BM25 index described above on strict misses.
The combined canonical input SHA-256 is
`e45fdc6c3eb1ee6fef30cc9dc0223dac689714e5106aab9c14064f25c62b90d5`.
Actual isolated seed: 5,183 documents, 9,883 passages. Exact stored
passage hash and three prior strict/OR parity checks passed; rollback
and private PostgreSQL shutdown succeeded. Both hash-pinned CPU models
were initialized separately after rollback. Identical per-claim inputs
were deduplicated including ordered record identity, hash and excerpt;
178 unique assessments, 119 nonempty model calls per model, no failures.

| Ranking | Annotated gold source supplied /40 | Gold source in top ten /40 | xsmall match / differ / unknown | FEVER match / differ / unknown |
|---|---:|---:|---:|---:|
| Strict | 1 | 1 | 0 / 0 / 40 | 1 / 0 / 39 |
| OR fallback | 21 | 27 | 9 / 14 / 17 | 10 / 5 / 25 |
| BM25 fallback | 31 | 36 | 9 / 12 / 19 | 10 / 6 / 24 |

OR baseline results reproduced exactly. On BM25 gold-source-hit cases
(31), xsmall matched 6, differed 11, abstained 14; FEVER matched 7,
differed 5, abstained 19. On nine without supplied annotated source,
xsmall 3/1/5, FEVER 3/1/5. On 20 unannotated open-corpus cases,
decisive proposal counts OR to BM25: xsmall 8 to 12, FEVER 7 to 7.
These are not measured false positives. Pooled nonempty CPU p50/p95
across the distinct paired requests: xsmall 263/331 ms, FEVER
1737/2082 ms (not production latency).

**Conclusion:** stronger retrieval alone does not improve annotation
match count or establish a reliable verifier. FEVER produced fewer
wrong-label proposals than xsmall but BM25 did not improve FEVER
accuracy; one additional label disagreement. Source hit is not
rationale containment, and annotation match is not proof of truth.
Next evaluate predeclared, query-aware bounded contiguous excerpt
selection without annotation-derived windows, and later independent
data/representative evidence absence. No runtime changes, no paid
calls, no public verdict or publishing decision. Two added focused
tests for frozen baseline and excerpt-aware assessment deduplication;
full isolated regression 574 passes, four standard model skips,
two regression warnings plus the retained recovery stderr deprecation.
Actual Compose config, signed process smoke and synthetic recovery
passed. The benchmark independently ran both real models.

## Query-aware contiguous evidence window

Frozen policy `idf-contiguous-window-v1`: keep every ranked record and
its verified original text; select one maximal contiguous whitespace-
token-bounded substring of at most 600 characters, maximizing the sum
of corpus-only Unicode casefolded word IDF for distinct query words
present. Ties choose earliest start, short passages preserved exactly;
overlong individual tokens skipped, no partial-token window invented.
No annotation, model score or test split enters excerpt selection.
Offsets checked against the exact hash-verified stored passage. This
is a lexical, not syntactic or semantic, selection policy.

`python -m app.scifact_excerpt_benchmark --archive ../../data/benchmarks/scifact/official-data.tar.gz --confirm-disposable`
from apps/api against a fresh disposable migrated DB. Actual same
5,183-doc/9,883-passage corpus, 35,545 distinct casefolded terms in
the window IDF dictionary; IDF construction 0.641s. Fixed train100/dev188
annotated samples, same BM25 source rankings; actual prior prefix
source/rationale counts matched exactly. DB rollback and shutdown passed.

| Split | Top-3 prefix → window | Top-3 gains/losses | Top-10 prefix → window | Top-10 gains/losses |
|---|---:|---:|---:|---:|
| Train 100 | 30 → 36 | 9 / 3 | 41 → 47 | 9 / 3 |
| Dev 188 | 56 → 69 | 16 / 3 | 79 → 94 | 17 / 2 |

Dev 608/1759 returned passage windows had nonzero offsets; window
selection p50/p95 7.4/13.1 ms per ranked query, excluding retrieval,
IDF initialization and production overhead. Exact rationale containment
remains limited; this measures the presence of annotated sentences, not
truth or semantic entailment.

Because containment improved, actual paired model comparison was run
on the frozen 60 claims with
`app.scifact_retrieved_nli --query-aware-window` and the existing
archive, xsmall, FEVER and disposable-DB arguments. Prior strict/OR
digest and the exact three-policy BM25 baseline digest
`e45fdc6c3eb1ee6fef30cc9dc0223dac689714e5106aab9c14064f25c62b90d5`
were verified before inference. The four-policy SHA-256 is
`8763209955f3ef46de152bd5fc6f73ce4927239d64e6269a86d325e5c2645f56`.
Both real pinned CPU models ran 179 nonempty calls each, 238 unique
assessments; no provider failures; prior exact predictions reproduced.
All 40 annotated cases:

| Model | BM25 prefix match / differ / unknown | BM25 window match / differ / unknown |
|---|---:|---:|
| xsmall | 9 / 12 / 19 | 9 / 14 / 17 |
| FEVER | 10 / 6 / 24 | 11 / 9 / 20 |

FEVER window gold-source-hit (31) 8/8/15; absent-source (9) 3/1/5.
xsmall window gold-source-hit 6/12/13; absent 3/2/4. Unannotated 20:
xsmall 12 and FEVER 7 decisive under both BM25 excerpt policies;
not false-positive labels. Pooled nonempty CPU p50/p95 256/354 ms
(xsmall) and 1749/2369 ms (FEVER), includes all distinct policies,
not serving latency. Private seed rollback and DB shutdown passed.

**Decision:** window selection improved evidence containment but did
not improve either verifier's reliability: FEVER got one additional
annotation match and three additional disagreements. Do not promote
the window or model to runtime. Further tiny lexical tweaks on this
same dev sample are not a substitute for a representative, independent
verifier evaluation. Use these results to motivate a bounded stronger
provider comparison with cost/privacy controls, while preserving the
existing public abstention. No paid calls. Seven new tests (including
sliding-window brute-force parity and exact prior digest guard), 13
focused tests, actual fresh full isolated validator 581 passed, four
standard model skips; separate real model run above. Compose config,
signed process smoke and synthetic recovery passed.
