# AVerImaTeC annotated QA text diagnostic (noncommercial research only)

This is an independent domain check of the existing offline **text** proposal
pipeline on an image-text claim dataset. It does not evaluate the image itself,
retrieve sources, verify evidence bytes, establish which claims are true, or
compute the official AVerImaTeC evidence-conditioned score. No training,
threshold tuning, runtime integration, paid requests or user data are involved.
Public verdicts continue to abstain.

## Source and license

Rui Cao, Zifeng Ding, Zhijiang Guo, Michael Schlichtkrull and Andreas Vlachos,
*AVerImaTeC: A Dataset for Automatic Verification of Image-Text Claims with
Evidence from the Web* ([paper](https://arxiv.org/abs/2505.17978),
[organizer site](https://fever.ai/dataset/averimatec.html)), provide annotated
claims, evidence questions/answers and labels. The organizer links
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This private
academic diagnostic is noncommercial only; do not use the dataset in a
commercial project, product corpus, training or deployed release without
appropriate separate rights. No dataset contents or images are redistributed.

Fixed dev artifact: [val.json](https://huggingface.co/datasets/Rui4416/AVerImaTeC/blob/7e77fb26a1ba86159ff5ba27b59f373b450d6fd0/val.json), 399,313 bytes,
SHA-256 `e9c61d6538acc8e8312cf3137ddf8e06efe2a8a2a5ab60583c56344ae8e81166`.
The CLI checks exact size and digest. Download and keep separately under the
ignored local `data/` directory for an authorized research use only. Do not
commit or publish the raw material, generated cases or model weights.

## Frozen selection and diagnostic protocol

- All 152 dev claims, in original order, no tuning or post-result case selection.
  Official label counts: 141 refuted, 4 supported, 6 not enough evidence,
  1 conflicting/cherrypicking. The split is very imbalanced; a majority-only
  guess matches 141/152 labels. Overall accuracy alone is misleading.
- For each annotated QA answer, retain complete extractive, abstractive or
  boolean text with a nonempty HTTP(S) source URL (not fetched or verified).
  Format the text as question + answer and, for boolean answers, the full
  recorded explanation. Strip no excerpts to fit 600 characters; omit overlong
  records, unanswerable/image-only records and missing text/source. Deduplicate
  normalized text; no label, author, fact-check article, justification, image,
  metadata, source URL or source ID reaches the model. The evaluator creates
  synthetic passage identities and calls the existing grounding gate.
- Report both nonoverlapping cohorts: 117 claims with all annotated answer
  records fitting the above textual criteria; 35 with some answer records
  omitted. Neither cohort implies that the text is sufficient for a
  multimodal verdict. All claims are included; 47 answer records omitted
  (21 image/unanswerable, 16 missing text/source, 10 too long). No images
  were downloaded or inspected; no static store or live search was queried.
- Use the already pinned xsmall ONNX and FEVER/ANLI candidate, without changing
  label mappings, aggregation or confidence policy. Compare text proposal
  labels against published **multimodal** labels. The annotation may rely on
  visual or multiple evidence items the model cannot see: a disagreement
  is diagnostic, not independently adjudicated falsehood. In particular, a
  non-unknown proposal for an insufficient-label claim is a safety concern,
  not independently established factual error.
- Each case runs through `verification_eval.evaluate_dataset` and the actual
  provider/grounding wrapper; public verdict is checked to remain
  `insufficient_evidence`. Report class-level confusion and abstention as
  separate from proposal-label matches. No evidence-conditioned shared-task
  metric. Do not tune using these dev outcomes or infer generalization.

Run from repository root with existing verified model dependencies, after
independently resolving the proper academic data use:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -m app.averimatec_text_diagnostic \
  --manifest data/benchmarks/averimatec/val.json \
  --model-directory models/nli_deberta_xsmall --provider xsmall
# Use models/fever_deberta and --provider fever for the second pinned model.
```

Cohort input digests (canonical JSON, sorted keys):

- all records fit: `65251995bd96f460a78fa8e7d1cc0627674117c86a1844ff2a02b9ef16407dc7`
- partial text: `9897a2321b122fa74fd7129909f6af1900945070e9fef397b23ffd6a219daa61`

## Measured offline results (December 30, 2026)

Both actual pinned model artifacts were downloaded, size/hash checked and used
on CPU; xsmall ONNX Runtime 1.32.0/tokenizers 0.23.3; FEVER torch 2.7.1+cpu,
transformers 4.57.3, tokenizers 0.22.2, sentencepiece 0.2.1. The cohort digests
were identical. No failed assessments. Both models' public reports abstained
on every case. For clarity, "match" below compares the internal four-way
text proposal with the published multimodal label, **not a fact-check score**.

| Provider | All text fits, matches / 117 | Partial QA, matches / 35 | Total matches / 152 | Non-unknown proposals | Non-unknown that disagree with label | Non-unknown on insufficient label / 6 |
|---|---:|---:|---:|---:|---:|---:|
| xsmall | 74 | 18 | 92 | 98 | 10 | 2 |
| FEVER | 67 | 16 | 83 | 88 | 10 | 1 |

Across the whole split, xsmall matched 87/141 refuted, 1/4 supported, 4/6
insufficient and 0/1 conflicting; FEVER matched 77/141, 1/4, 5/6 and 0/1,
respectively. All records fitting text does not mean visual information is
unnecessary. The tiny minority label counts preclude a dependable
class-specific estimate. FEVER abstained on ten additional cases overall;
it did not reduce the absolute count of decisive label disagreements. Neither
model is promoted. The finding is that text-only evidence inference is not
a sufficient replacement for multimodal verification. A representative,
properly licensed image-and-source evaluation and a more capable grounded
verifier remain necessary. Do not micro-tune on this dev split.

### Backend regression

Five new focused synthetic adapter tests passed (including gold-metadata
exclusion at the actual evaluator interface). Fresh isolated Linux release
validation with `--recovery-drill`: 648 passed, four deliberately skipped
opt-in model tests, two dependency warnings; actual Compose configuration
render, signed separate API/worker process smoke (default safe failure),
quiesced synthetic paired backup/restore, and private database shutdown passed.
The evaluation model runs above were separate actual offline runs; no actual
container execution, live image/evidence retrieval, paid API or deployment.
