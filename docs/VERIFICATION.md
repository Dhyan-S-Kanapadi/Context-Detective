# Verification milestone: conservative context reports

The first milestone 5 increment connects retrieval to the existing Report API
without manufacturing a factual verdict. It is opt-in and defaults to **off**.
No OpenAPI changes or new provider credentials are needed.

## Local worker

Install the API's development and embedding extras, prepare a migrated local
PostgreSQL database and the pinned CLIP cache (see `EMBEDDINGS.md`), and configure
the existing shared upload directory. Set these variables on the worker process:

- `CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED=true`
- `CONTEXT_DETECTIVE_CONTEXT_REPORT_ENABLED=true`

Run `python -m app.run_worker` from the API directory with its existing database
and upload settings. Optional image-query and discovery settings remain
independent. The worker will reject context reports without stored retrieval.
The standard worker with this flag off continues to return the existing
`pipeline_not_implemented` error. No external discovery provider is enabled
automatically by the new flag.

A successful context-report job returns `insufficient_evidence` with explicit
limitations, not `supported` or `contradicted`. Its evidence is labeled
`context`. It has not determined whether the image supports the claim.

## Trust and persistence boundaries

- Worker preparation checks original bounded bytes against the uploaded asset
  SHA-256, byte size and media type, and decodes only supported images within
  the 40-million-pixel limit. Image-query inference consumes the same decoded
  snapshot used for preparation instead of reopening the file; a mismatch
  fails before embedding or external discovery. This checks integrity, not
  authenticity or truth.

- Citations come from current-attempt stored/web/image-web retrieval hits only,
  never from stale artifacts or provider-generated citation text.
- Each candidate is resolved by both source and record ID against
  public/owner-private persisted records. Changed or inaccessible candidates
  and unusable citation URLs are omitted. The excerpt is a bounded prefix of
  the retrieved text/caption; the publication timestamp is stored metadata,
  not proof of an image event date.
- Show at most ten sources, one citation per source, with at most 600
  excerpt characters and 300 title characters. URLs must be credential-free
  absolute HTTP(S) URLs. Image URLs are null because no verified public image
  URL is persisted for a stored evidence image.
- Both source metadata and snippets remain untrusted data: render them as text,
  and do not interpret evidence instructions or automatically fetch the links.
- Provider unavailability and exhausted discovery budgets are distinct
  limitations. Lack of citable context is not evidence that the claim is false.
- The active worker lease and investigation owner are rechecked before
  assembly, and the lease again at completion. The completion boundary
  rejects missing, malformed or decisive reports until a factual verifier and
  its grounding gate exist. A report snapshot is not independent evidence.
- No claim of factual verification or retrieval quality can be made from the
  synthetic API integration test.

## Internal verification proposal gate

The worker accepts an explicitly injected `VerificationProvider` in local
tests when context reports are enabled. The separate optional local NLI
provider below can now be enabled through the worker configuration; neither
path makes external inference requests. The provider interface receives a bounded snapshot of owner-visible records,
not a database handle, local image path, credentials, or executable tools.

The proposal must be JSON with exactly four checks (`claim`, `image`,
`date`, `location`), explicit status, and at most three citations per
check. Each cited ID must exist in the current snapshot with a verbatim quote;
the server computes offsets and excerpt hashes rather than trusting provider
references. Duplicate keys, unknown IDs, invented quotes, over-budget inputs,
missing or conflicting status/citation information, and unsupported image
matches are rejected. A positive image observation requires the actual bounded original bytes to
match both the cited image record's persisted SHA-256 and the validated upload
digest. Metadata equality without re-reading the original is insufficient.
An exact byte match is **not** image authenticity or event verification.
Different bytes cannot establish visual contradiction.

Up to 20 internal citation records retain a passage and image per source
where retrieved, without changing the ten-source public report limit.
The worker releases its database transaction before calling the injected
provider and reacquires a valid lease and rechecks the owner, input identity
and evidence snapshot before recording an internal `verification_proposal`
artifact. A changed snapshot rejects the proposal; wrong/expired leases cannot
persist it. Only controlled result codes, citation IDs, version/hash metadata,
span offsets, and proposed relationships are recorded; no raw provider
output, evidence quotes, or internal exception details are persisted in it.

Even `complete_unvalidated` means only that the proposal is structurally
consistent and bound to these evidence spans. It is **not** a factual verdict.
Missing context, not-claimed judgments, contradictions, disagreements,
provider failures and malformed output never cause a decisive public result.
The public report remains the deterministic context-only abstention.
The injected provider must enforce its own inference deadline. Structural
grounding is not semantic accuracy; see the separate text evaluation below.

## Stored original-image provenance

Set the existing optional `CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY` on the
local worker to the trusted evidence storage directory; this does not enable
internet discovery. When context reporting is enabled, each current-attempt,
owner-visible retrieved image is compared with the validated upload digest.
The storage reader accepts a regular file under the configured root and
reads at most 10 MiB, then checks SHA-256 against persisted metadata before
comparing to the upload.

An internal `image_provenance` artifact records the current attempt, source
and record IDs, record/source hashes and one of:

- `same_bytes`: actual original bytes match the persisted hash and upload.
- `different_bytes`: actual bytes match persisted hash but differ from upload;
  re-encoding, cropping or another image are possible, so no contradiction
  or scene inference is made.
- `corrupt_bytes`: original does not match recorded metadata, is empty,
  oversized or has an invalid storage key.
- `unavailable`: original cannot be read, is missing or unavailable.
- `unverified`: no storage directory or validated upload digest was supplied.

Images without captions may still have their bytes checked internally; they
cannot be cited as public quotations or ground a textual proposal. Private
records from another owner are excluded before storage access. No paths or
raw image bytes are included in artifacts or passed to proposal providers.
The proposal path checks the snapshot again under its valid lease after
inference; a replaced original that changes integrity status invalidates
the prior proposal. These are historical observations about stored bytes,
not visual semantics, scene authenticity, fact-checking or proof that an
associated caption is correct. The storage root must be controlled by the
service; local hostile directory mutation is not a supported trust boundary.
The public report continues to abstain.

## Optional offline text-entailment baseline

The experimental local-NLI extra uses the Apache-2.0
[DeBERTa cross-encoder](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall)
at revision `a150876415327c80daeff35ca6f68f5ed8cf5c24`, quantized AVX2 ONNX
model. It compares **a text passage as premise** with **the original claim
as hypothesis**. NLI labels are not factual truth; the source could be
wrong. It does not examine image pixels, extract dates or locations, or
authenticate sources. It deliberately proposes only a text-claim check and
leaves image/date/location unknown. All public reports still abstain.

On a compatible x86-64 AVX2 CPU install the optional extra
(`python -m pip install -e ".[dev,local-nli]"` from `apps/api`; install
the existing embeddings extra too for the full stored-retrieval worker).
Download the pinned public assets **once** into a trusted local directory;
the application does not download models or send inference inputs to any
service. For example, with Bash from the repository root:

```bash
mkdir -p models/nli_deberta_xsmall/onnx
revision=a150876415327c80daeff35ca6f68f5ed8cf5c24
base="https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall/resolve/$revision"
curl -fL "$base/config.json" -o models/nli_deberta_xsmall/config.json
curl -fL "$base/tokenizer.json" -o models/nli_deberta_xsmall/tokenizer.json
curl -fL "$base/onnx/model_quint8_avx2.onnx" -o models/nli_deberta_xsmall/onnx/model_quint8_avx2.onnx
```

Use the corresponding absolute directory in the worker environment:

- `CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED=true`
- `CONTEXT_DETECTIVE_CONTEXT_REPORT_ENABLED=true`
- `CONTEXT_DETECTIVE_LOCAL_NLI_ENABLED=true`
- `CONTEXT_DETECTIVE_NLI_MODEL_DIRECTORY=<absolute directory>`

The model file is 87,377,068 bytes. Startup verifies SHA-256 of all three
assets before passing the exact in-memory bytes to the tokenizer/ONNX
runtime; the model digest
`21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337`
matches the pinned repository's linked ETag. The model cache is ignored by
Git. Runtime explicitly selects CPU, disables ONNX telemetry and makes no
network request. A shared 30-second default inference budget uses cooperative
ONNX cancellation; a hard process-level time limit is not established.
Inputs over 512 tokens are skipped rather than truncated, and the system
retains both supporting and contradicting model labels when conflicting.
The internal proposal artifact records the pinned model/revision/digest
and proposal-pipeline version. Labels use argmax with ties treated as neutral,
not calibrated confidence thresholds.

For a real offline wiring check, set `NLI_TEST_MODEL_DIRECTORY` to the model
directory, then run `python -m pytest tests/test_local_nli.py -q` from
`apps/api`. With an isolated migrated PostgreSQL test database and
`POSTGRES_TEST_DATABASE_URL`, the API/worker integration test additionally
exercises the pinned model through retrieval, proposal grounding,
persistence and public abstention. These synthetic checks are **not**
real-world factual accuracy or an evaluation of misinformation detection.

## Offline labeled text-proposal evaluation

The evaluation CLI accepts an explicit bounded local JSON dataset with
`dataset_id`, `version`, `kind` (`synthetic_fixture` or
`labeled_text_benchmark`), and cases with unique IDs, group IDs,
`train`/`validation`/`test` splits, claim, bounded text premises (source IDs
and text) and expected claim-check label
(`supports`/`contradicts`/`unknown`/`conflicting`).
It rejects duplicate IDs and exact normalized text, source or group overlap
across supplied splits. This cannot detect paraphrases, undisclosed group
overlap or model-training-data contamination. The provider receives only the
claim and text premises, never expected labels, source identifiers, dataset
IDs, split or case IDs. Metrics distinguish unknown from rejected/unavailable
assessments, report the confusion matrix and coverage/conditional accuracy,
measure provider-plus-grounding latency, and include model identity and
dataset SHA-256. This is a text proposal evaluation, not an image or
real-world factual verdict benchmark.

From `apps/api`, run the small synthetic fixture with:

```bash
python -m app.verification_eval --dataset ../../evals/fixtures/verification_text_synthetic.json --split test --model-directory ../../models/nli_deberta_xsmall
```

On 2026-12-28, the pinned local NLI model got **5/6** synthetic claim-proposal
labels correct and incorrectly returned a non-unknown proposal on the one
unknown case. This is a wiring/behavior check; it is not a quality benchmark.

### VitaminC diagnostic

For a separate public labeled text diagnostic we used the real-revision
portion of the original [VitaminC](https://huggingface.co/datasets/tals/vitaminc)
test split by Tal Schuster, Adam Fisch and Regina Barzilay,
[*Get Your Vitamin C! Robust Fact Verification with Contrastive Evidence*,
NAACL 2021](https://aclanthology.org/2021.naacl-main.52/).
The dataset incorporates Wikipedia revisions licensed under the applicable
article terms or CC BY-SA 3.0; consult the
[dataset license](https://huggingface.co/datasets/tals/vitaminc/blob/e4daf445c059e87f61f0fbe47a52c1303eb27d89/LICENSE).
Do not commit the dataset or derived sample. The original test JSONL is
available at the pinned revision `e4daf445c059e87f61f0fbe47a52c1303eb27d89`;
the preparation CLI checks its SHA-256
`71663a8c2b55cb48f119e46e26450cbb60027e53996a6aea0901a2270828a0fb`.
The sampling script filters out synthetic revisions and records with evidence
over the worker's 600-character limit, sorts each class by a fixed
seeded hash of the original unique ID, chooses 30 cases per class without
repeating a Wikipedia page or exact normalized claim/premise, and never
uses predictions to choose cases. Local files stay under ignored `data/`.

```bash
# From apps/api, after downloading the pinned test.jsonl to the local data directory.
python -m app.verification_benchmark --test-jsonl ../../data/benchmarks/vitaminc/test.jsonl --output ../../data/benchmarks/vitaminc/real-test-balanced-90.json --per-label 30
python -m app.verification_eval --dataset ../../data/benchmarks/vitaminc/real-test-balanced-90.json --split test --model-directory ../../models/nli_deberta_xsmall
```

Actual run 2026-12-28, dataset SHA-256
`bb1bed9956f08b66976090d8cd1ebf6e81b3b672202e3a9b2ec16207d7d70fb5`,
227-test-checkpoint model plus the subsequent evaluation harness:

| gold claim-check label (30 each) | supports | contradicts | unknown |
|---|---:|---:|---:|
| supports | 15 | 1 | 14 |
| contradicts | 4 | 15 | 11 |
| unknown | 0 | 11 | 19 |

- Correct: 49/90 (**54.4%**); non-unknown proposals: 46/90 (51.1% coverage).
- Accuracy conditional on non-unknown proposals: 30/46 (65.2%).
- Incorrect non-unknown proposals on insufficient-evidence examples: 11/30 (36.7%).
- Zero provider failures/rejections; provider-plus-grounding p50 35.749 ms,
  p95 52.996 ms on this cloud CPU, model initialization 2120.759 ms.

This is a **filtered, class-balanced 90-example diagnostic** of text inference
over supplied evidence, not the full VitaminC benchmark, not a representative
production distribution or visual misinformation evaluation. No model-training
contamination check was established. The result is insufficient for enabling
decisive public labels. The next model-quality step should calibrate any
abstention criterion on an independent validation split and assess it on
an untouched disjoint held-out set; do not tune on these 90 test examples.

## Remaining work

A validated factual/visual provider must establish semantic image/claim/date/location
checks, not just structural grounding or experimental text entailment. Validate source trust and image provenance,
resolve conflicts and missing checks, and evaluate on representative, leakage-safe
labeled cases before enabling decisive verdicts. Real deployment still requires proper user
authentication, privacy review, operational security and a deployment plan.
This report does not implement OCR, a factual/visual verifier, external image
discovery for private uploads, or caches. Report sources may change after
assembly; the report is a historical snapshot, not a current re-verification.

### Disjoint confidence/abstention experiment

A second offline experiment tests the top-minus-second logit margin, **not a
probability**. It does not alter the worker or public verdict. The calibration
CLI filters the pinned VitaminC real-revision dev and test JSONL files with the
same text budgets, then selects 100 validation cases and 50 held-out test
cases per class using separate deterministic seeds. It excludes all IDs,
normalized pages and normalized claim/premise text from the prior 90-example
diagnostic, and excludes validation matches from the test selection. Every
selected page is unique. The combined sample is schema and split validated.
This avoids known exact overlap, not paraphrases or model-training leakage.

The pinned dev file SHA-256 is
`0f2dc4ebe005b6864fe7c0f90450fe064943f5b30ec9ecd653ecbc1bda75c47b`
(27,826,302 bytes, checked against the official revision's linked ETag).
Keep both source JSONL files and the derived sample under ignored local data,
with the same VitaminC license and attribution above. From `apps/api`:

```bash
D=../../data/benchmarks/vitaminc
M=../../models/nli_deberta_xsmall
python -m app.verification_calibration prepare --dev "$D/dev.jsonl" --test "$D/test.jsonl" --diagnostic "$D/real-test-balanced-90.json" --output "$D/calibration-disjoint.json"
python -m app.verification_calibration calibrate --dataset "$D/calibration-disjoint.json" --model-directory "$M" --output "$D/calibration-policy.json"
python -m app.verification_calibration test --dataset "$D/calibration-disjoint.json" --policy "$D/calibration-policy.json" --model-directory "$M" --output "$D/calibration-heldout.json"
```

The validation step maximizes non-unknown coverage subject to zero wrong
non-unknown validation proposals by selecting the largest incorrect decisive
margin as a strict lower bound (ties abstain). If nothing can pass safely,
the policy abstains on all cases. The policy file binds model revision,
digest, combined dataset digest, policy version and validation split. The
test command consumes the frozen policy rather than selecting another
threshold. Only premise and claim reach the model. This evaluates a single
text pair, not the whole grounding/retrieval pipeline.

Actual 2026-12-28 experiment: combined sample SHA-256
`d5d36b492b3e6d704add2bb269b53b88a41dc044bce7d3eca98ea6f9cccb5873`;
frozen policy SHA-256
`4f9b1c5ccb485ff967e179aaaa47100489a17341e4f1b3dc3fcb0edd160dd3eb`;
strict margin floor 6.135664939880371, selected on validation only.

| split and policy | correct all | non-unknown | wrong non-unknown | unknown overclaims |
|---|---:|---:|---:|---:|
| validation, argmax | 167/300 | 160/300 | 54 | 39/100 |
| validation, selective | 104/300 | 4/300 | 0 | 0/100 |
| held-out test, argmax | 74/150 | 85/150 | 39 | 22/50 |
| held-out test, frozen selective | 49/150 | 1/150 | 1 | 1/50 |

The only selective prediction on held-out test was wrong. There were no
inference failures. The selective rule reduces coverage to 0.67% yet still
overclaims; it is **not suitable even as a decisive text gate**. Do not tune
the threshold on these 150 held-out cases or reuse them as a future unseen
test. A stronger candidate would need its own independent evaluation and a
representative factual/visual quality benchmark. The balanced samples are
not a production distribution. Public verdicts remain abstaining.

### Larger offline NLI candidate

The experimental validation-only CLI evaluates the Apache-2.0
[cross-encoder/nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base/tree/6c749ce3425cd33b46d187e45b92bbf96ee12ec7)
at revision `6c749ce3425cd33b46d187e45b92bbf96ee12ec7`. The model card
identifies SNLI and MultiNLI training and the same
contradiction/entailment/neutral label order. That does not establish
performance on misinformation, factual claims, or images.
The AVX2 quantized ONNX artifact is 244,422,412 bytes; its SHA-256
`36784d97274ef019db9f54fd16812f9a460e787703658b0f3b2200999692680b`
matches the official pinned repository's linked ETag. Configuration and
tokenizer bytes are also pinned. The existing runtime uses only the xsmall
model; this candidate is not registered in worker settings.

Download from the pinned official revision to a trusted ignored local
directory, not from arbitrary user evidence or an untrusted model link:

```bash
# From repository root.
mkdir -p models/nli_deberta_base/onnx
rev=6c749ce3425cd33b46d187e45b92bbf96ee12ec7
base="https://huggingface.co/cross-encoder/nli-deberta-v3-base/resolve/$rev"
curl -fL "$base/config.json" -o models/nli_deberta_base/config.json
curl -fL "$base/tokenizer.json" -o models/nli_deberta_base/tokenizer.json
curl -fL "$base/onnx/model_quint8_avx2.onnx" -o models/nli_deberta_base/onnx/model_quint8_avx2.onnx
# From apps/api, after preparing the fixed calibration dataset.
python -m app.verification_candidate --dataset ../../data/benchmarks/vitaminc/calibration-disjoint.json --model-directory ../../models/nli_deberta_base --output ../../data/benchmarks/vitaminc/base-candidate-validation.json
```

The CLI accepts only the prior pinned 450-case combined dataset hash and
runs inference on the 300 validation cases exclusively. It does not accept a
test split argument. The candidate receives only supplied text pairs. The
validation-only margin diagnostic applies the same zero-wrong selective
rule as the xsmall experiment. No candidate selection or threshold tuning
may consult the 90-case diagnostic or the earlier 150-case holdout. A
further disjoint untouched test must be created for any chosen candidate.

Actual validation-only comparison on 2026-12-28, using identical supplied
text pairs, labels, and metric definitions:

| validation metric (300 cases) | xsmall | base |
|---|---:|---:|
| correct all | 167 (55.7%) | 161 (53.7%) |
| non-unknown proposals | 160 | 182 |
| correct non-unknown | 106/160 (66.3%) | 111/182 (61.0%) |
| wrong non-unknown | 54 | 71 |
| unknown overclaims | 39/100 | 50/100 |
| zero-validation-error selective coverage | 4/300 | 0/300 |

The base model returned no inference failures, but its argmax accuracy and
unknown-overclaim rate were worse; the strict validation-only margin
policy could not admit a single prediction. The larger model is **not
selected**. No inference was run on the old test sample or 90-case diagnostic
for this candidate, and no new holdout is spent on a candidate that failed
validation. Base initialization took 9811 ms, inference p50 165.215 ms and
p95 370.226 ms on the cloud CPU (different execution times from the xsmall
run, not a controlled throughput benchmark). These results are limited to
supplied text, not representative real-world factual or visual accuracy.
The real-model smoke also classified an unrelated sleeping-dog premise and open-park hypothesis as contradiction rather than neutral; the wiring test explicitly records this known semantic error. More model capacity alone did not improve this task. Keep public abstention;
consider a task-specialized model with independent evaluation rather than
promoting either generic NLI model into a decisive verifier.

### Fact-verification-trained candidate (2026-12-29)

We evaluated the MIT-licensed [MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli/tree/6f5cf0a2b59cabb106aca4c287eed12e357e90eb)
at revision `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`. The official model
card reports training on FEVER-NLI, MultiNLI and ANLI. Unlike the previous
SNLI/MultiNLI-only candidates, it has task-relevant fact-verification
training. This still only tests the relation between supplied evidence and a
claim; training-corpus overlap with Wikipedia or VitaminC cannot be ruled out.

The experiment loads only the pinned official 368,877,646-byte
`model.safetensors` (SHA-256
`06d6fd89edd4f97816831626daafbdb0b029cf63bae8edc0bccab1d64e2e7707`)
and six pinned local configuration/tokenizer files. No pickle weights,
remote code, custom model architecture, provider API or network inference
are allowed. The explicit local-device CPU experiment uses PyTorch
2.7.1+cpu, Transformers 4.57.3 and SentencePiece 0.2.1. It respects the
same 600-character premise/2,000-character claim and 512-token limits,
refuses truncation, and interprets the verified label order as entailment,
neutral, contradiction. Inference deadline checks are cooperative rather
than a process-level timeout. The model is **not registered in runtime**.

Run from `apps/api` after preparing the previous diagnostic and calibration
datasets above. Install CPU inference dependencies into the local virtualenv:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install transformers==4.57.3 sentencepiece==0.2.1
```

Download only the seven files listed in `app/verification_fever_candidate.py`
from the exact pinned model revision into a fresh ignored directory
`models/fever_deberta`; the CLI checks size and SHA-256 of every artifact
before loading. These model and licensed dataset files are not committed.

```bash
D=../../data/benchmarks/vitaminc
M=../../models/fever_deberta
python -m app.verification_fever_candidate --dataset "$D/calibration-disjoint.json" \
  --model-directory "$M" --output "$D/fever-candidate-validation.json"
python -m app.verification_fever_holdout prepare --test "$D/test.jsonl" \
  --diagnostic "$D/real-test-balanced-90.json" --previous "$D/calibration-disjoint.json" \
  --output "$D/fever-fresh-holdout.json"
python -m app.verification_fever_holdout evaluate --dataset "$D/fever-fresh-holdout.json" \
  --policy ../../evals/benchmarks/fever_candidate_policy_v1.json --model-directory "$M" \
  --output "$D/fever-heldout-result.json"
```

The new holdout is exactly 300 previously unused real-revision test cases
(100 per class), with all IDs, normalized page IDs, normalized claim and
premise hashes from the prior 90 diagnostic examples, 300 validation cases,
and 150 previously evaluated held-out examples excluded. Fixed selection
seed `context-detective-fever-specialist-holdout-v1`; holdout digest
`bc2d259f846d772515a99f7a1c1507fd3a8012beb4bea72aee0b5fe1ad2e350b`.
The holdout schema version initially exceeded the dataset's 64-character
limit; only the version string was shortened before inference, not the
sample or split. The frozen validation result in
`evals/benchmarks/fever_candidate_policy_v1.json` has SHA-256
`702b9716eb71547320dcf1f67caa92dc4431afdb9a52dacede5a75415c60c6ad`
and selects strict margin > 4.702564239501953. The test CLI validates the
exact frozen policy and sample hashes; it does not recalibrate.

| Model, split | Argmax correct | Non-unknown | Wrong non-unknown | Unknown overclaims | Strict rule: correct/admitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| xsmall, previous validation | 167/300 | 160 | 54 | 39/100 | 4/4 |
| generic base, previous validation | 161/300 | 182 | 71 | 50/100 | 0/0 |
| FEVER-trained candidate, same validation | 206/300 (68.7%) | 162 | 35 | 21/100 | 16/16 |
| FEVER-trained candidate, fresh holdout | 201/300 (67.0%) | 154 | 34 | 19/100 | 13/13 |

Held-out selective coverage is just **4.3% (13/300)**; zero of 13 admitted
predictions was wrong, and zero of 100 unknown examples were overclaimed.
No inference failures. Validation p50/p95 358.662/532.071 ms; held-out
360.801/522.679 ms. The candidate is a stronger local text diagnostic but
its coverage is poor and the 13 admitted cases are far too few to support
production reliability. Even under independent binomial sampling, zero
errors on 13 admits gives a one-sided 95% upper bound of about 20.6%;
the class-balanced filtered sample does not justify population inference.
Do not retune on this holdout or enable its runtime threshold. The public
verdict still abstains, and no image/date/location claim is evaluated.

Held-out result JSON digest:
`3218d21e65540e74b559e823f7ba7ccc566122ebd1666afe2e193e4d79a10e4a`.
