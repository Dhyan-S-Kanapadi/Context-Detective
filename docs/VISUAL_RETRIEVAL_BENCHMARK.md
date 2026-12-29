# Public-image archive-origin retrieval diagnostic (v1)

This is a **retrieval diagnostic**, not a factual or visual verdict benchmark.
It asks whether the existing stored retrieval pipeline retrieves a known
archive reference from a modified copy of the photo. It does not judge
whether a user's entire caption is true, detect manipulation, verify event
dates, or establish real-world misinformation accuracy.

## Corpus and provenance

The fixed manifest `evals/benchmarks/nasa_apollo_v1.json` contains twelve
NASA Johnson Space Center archive photos, three per Apollo 11, 12, 15 and
17 (lunar module/lander scene, flag, and equipment/rover). These visually
similar mission scenes act as distractors. The items are a deliberately
small curated sample of the official NASA Image and Video Library search
results, not a random sample or independent population. The manifest pins
the exact 640-pixel archive preview JPEG lengths and SHA-256 digests,
archive item links/IDs, archive dates, credit, and brief paraphrased scene
descriptions. Dates are archive metadata, not independent factual
verification. No images or third-party dataset payloads are committed.

The [NASA images and media usage guidance](https://www.nasa.gov/nasa-brand-center/images-and-media/)
permits educational/informational use of NASA-made imagery, subject to its
specified exceptions. The selected archive items identify JSC and do not
indicate third-party creators in the retrieved metadata. Use is limited to
local educational testing; do not imply endorsement, commercial rights
in recognizable people, or trademark permissions. Cite NASA/JSC and the
individual linked archive record when presenting a photo. The manifest SHA-256 is
`cd15727559ee8859981f70302cd8d5cdd12dbae0faceca7d2490b965f68f4882`.

Obtain exact manifest assets individually into an ignored directory such as
`data/benchmarks/nasa-apollo/images/`; verify hashes before running. The
CLI does not fetch any URLs and refuses alternate bytes/manifest.

## Query protocol

Each reference receives two synthetic queries, fixed before inference:

- Aligned: use the reference's short paraphrased archive caption.
- Mismatched: use the next selected mission's caption of the same general
  subject category (11→12→15→17→11). This is a deliberately generated
  diagnostic mismatch, not a claim that NASA mislabeled the image.

Text-only and multimodal runs use the same query text in both groups.
For multimodal retrieval use the target photograph cropped centrally to
80% extent, resized to a maximum 320 pixels and JPEG-reencoded at quality
80. This is a near-duplicate archive-origin identification task and may be
easier than finding independently photographed events. The expected source
is the target image archive ID, not the mission text in a mismatched caption.
Expected IDs and group labels are not sent to embedding or retrieval.
The benchmark uses the existing source visibility, embedding cache,
pgvector rank queries and reciprocal-rank fusion. Source IDs are stable
UUIDs to avoid nondeterministic tie ordering. It evaluates k=1,3,5 separately
because the existing candidate budget depends on k; recall (one target)
and reciprocal rank use unique sources within the returned hit limit.
Images are not ingested as user evidence; database benchmark rows reference
local fixtures only and are rolled back, not presented as persisted
production sources.

## Local CPU execution

The existing project CLIP checkpoint
[pinned revision](https://huggingface.co/sentence-transformers/clip-ViT-B-32/tree/afe976e3f4ea04b633edb0089a7e5088ddbe9212)
is used. The public 605,266,175-byte original weights digest is
`a62934cf6216e42859223aed2df08b4f1bd0042cb31be80d2db5cd54f71c0d16`
verified against the repository's LFS metadata; configuration and tokenizer
assets are verified against official Git blob IDs and local SHA-256.
The benchmark checks the cached runtime files before loading. The mirror's
model card does not state a license in its metadata; this is local evaluation
of the repository's existing selected checkpoint, not redistribution. Use
only trusted pinned cache roots. Do not commit weights, cache, or photos.

A supported environment used Python 3.12, CPU PyTorch 2.7.1+cpu,
SentenceTransformers 5.1.2 and Transformers 4.57.3. The first real run
caught a compatibility bug: that CLIP module reported no embedding dimension
via SentenceTransformers, although the loaded CLIP config's projection is
512. The adapter now checks the loaded projection and rejects inconsistent
dimensions rather than passing an invalid cache identity. Actual returned
vectors still undergo normal length, finiteness and normalization checks.
The benchmark does not change CLIP preprocessing or ranking policy.

From `apps/api` with a **fresh disposable** migrated PostgreSQL/pgvector
database and the verified cached model:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# DATABASE_URL must point to an empty disposable local DB.
python -m app.visual_retrieval_benchmark --manifest ../../evals/benchmarks/nasa_apollo_v1.json --image-root ../../data/benchmarks/nasa-apollo/images --model-cache ../../models/clip-cache --confirm-disposable
```

The CLI refuses an existing evidence/cache corpus, uses one PostgreSQL
transaction for the corpus and retrieval, and rolls it back even on failure.
It is an operator-only evaluation command, not an API route. Never run on
a production database. This diagnostic does not issue live inference or
discovery calls and no user images are used.

## Measured result (2026-12-29 IST)

Fresh local PostgreSQL 16.2 with pgvector, actual pinned CPU CLIP,
12 indexed reference previews, 24 transformed query cases (12 per group).
All aligned cases returned their target at rank one in both modes; the aligned
text is the same description indexed as evidence, so this is a positive
control, not an independent generalization measure. For deliberately wrong
mission captions:

| mode | recall@1 | recall@3 | recall@5 | MRR@5 |
|---|---:|---:|---:|---:|
| text-only | 0/12 | 7/12 | 8/12 | 0.2778 |
| multimodal | 0/12 | 8/12 | 11/12 | 0.3639 |

The real image query recovered three additional archive origins within the
top five, but **no** mismatched query had the correct image origin at rank
one. The current fusion does not resolve conflicting evidence streams:
rank increases are not proof of truth. A future diagnostic should use
distinct photographs/mission groups, evaluate source-level ranking and
dedicated image-origin candidates without tuning on these 24 cases and
calling them unseen, and keep visual/claim/date/location checks separate.
The model initialized in 14.738 seconds after cache validation on the
cloud CPU. PostgreSQL confirmed zero evidence sources and embedding cache
rows after rollback. This is not a controlled latency/throughput measure.

Measured JSON result SHA-256: `8a00f536c995d7adb7ded28f670534cea823ef354de0608da0f973cc933aeebc`. Full fresh PostgreSQL regression with both real local NLI checkpoints: 307 tests passed (2 existing jsonschema warnings).

The measured results are useful for designing improved candidate generation,
not for enabling decisive public verification. There is no real-world
factual or visual verdict accuracy claim.

## Independent image-origin development comparison

After observing the above failure, the separate source-deduplicated image-only
candidate stream was implemented without changing the original text or
multimodal ranking. The same pinned development sample was replayed using the
same actual CPU CLIP and PostgreSQL. This is deliberately **not an unseen
holdout**, and the near-duplicate target images are already in the corpus.

| mismatched caption mode | recall@1 | recall@3 | recall@5 | MRR@5 |
|---|---:|---:|---:|---:|
| text-only | 0/12 | 7/12 | 8/12 | 0.2778 |
| original multimodal | 0/12 | 8/12 | 11/12 | 0.3639 |
| independent image-origin | 12/12 | 12/12 | 12/12 | 1.0000 |

All twelve aligned cases also hit rank one in all three modes. The image
stream is independent of caption text, so these are 12 distinct transformed
image queries, not 24 independent visual examples. This development result
supports keeping image-origin candidates visible when caption text conflicts.
It does not establish authenticity, date, location, scene identity,
source trust, or an accuracy threshold. The worker records this independent
stream separately and only uses it as unverified context, preserving public
abstention. PostgreSQL verified zero sources/cache rows after rollback; no
paid provider or private upload was used. A distinct event/photo-grouped
holdout and negative pairs are required before defining any visual-match
decision policy.

Development replay JSON SHA-256: `af6b3b0c70f0261a176f2202c0887888817a3a3a50113a32c6062f05f53891ec`. Full fresh PostgreSQL regression: 314 passed, with both pinned local NLI models and two existing jsonschema warnings.

## Independent mission holdout and open-set retrieval diagnostic

The fixed manifest `evals/benchmarks/nasa_apollo_holdout_v1.json` contains
12 NASA/JSC archive previews, six each from Apollo 14 and 16, distinct from
the development missions 11/12/15/17. It was selected from the official
[NASA Image and Video Library](https://images.nasa.gov/) search results for
"Apollo 14 lunar surface" and "Apollo 16 lunar surface" (image media,
page size 50) before model inference. Selection intentionally covers separate
archive subjects (lander, flag, geology, terrain and scientific equipment)
within the two missions with visually related distractors. Records with
obvious date/title mismatches or third-party creator metadata were excluded;
the manifest pins archive-provided dates, preview URLs, paraphrased captions,
byte sizes and SHA-256 values, not independently certified historical facts.
The model never sees the expected ID during retrieval. The exact manifest
SHA-256 is `b8f67011569f39d8f6a533fc09bc52c8a95c800e12f92fcbb2835f81daf3fc90`.
No image bytes are included in Git; download the designated previews into a
separate ignored directory using the same hash verification approach as the
development sample. Both manifests are pinned and checked for cross-split
ID/hash overlap and mission grouping.

Run a development-only calibration and then a separate holdout evaluation
against an explicitly disposable empty migrated PostgreSQL database.
For each transformed image, the image-only source-deduplicated top two
are fetched. With the target present, rank one's score is retained; with
the target excluded, the best other source is exactly the second hit if
rank one is correct, or the first hit otherwise. Each gallery has at least
two distinct sources. The target identity is used only in the scoring
function. Freeze a **strict** cosine floor equal to the maximum development
absent-target score or wrong top-one score. This selects the largest
development coverage under zero observed wrong admitted matches and zero
observed absent-gallery false matches for that one-dimensional policy.
If all positives fall at or below it, coverage is zero and conditional
accuracy undefined, not perfect. The holdout run cannot overwrite or
recalibrate the frozen policy; the SHA-256, development manifest, model
identity, model artifact hash, protocol and transform must match.

```bash
# From apps/api, with the same pinned local CLIP cache and database setup:
python -m app.visual_holdout_benchmark calibrate \
  --development-manifest ../../evals/benchmarks/nasa_apollo_v1.json \
  --image-root ../../data/benchmarks/nasa-apollo/images \
  --model-cache ../../models/clip-cache \
  --policy /tmp/visual-origin-policy.json --confirm-disposable
sha256sum /tmp/visual-origin-policy.json
# Substitute the actual frozen digest from the previous command.
python -m app.visual_holdout_benchmark evaluate \
  --development-manifest ../../evals/benchmarks/nasa_apollo_v1.json \
  --holdout-manifest ../../evals/benchmarks/nasa_apollo_holdout_v1.json \
  --image-root ../../data/benchmarks/nasa-apollo-holdout/images \
  --model-cache ../../models/clip-cache \
  --policy /tmp/visual-origin-policy.json --policy-sha256 ACTUAL_DIGEST \
  --confirm-disposable
```

The gallery exclusion is a simulated open-set retrieval negative, not an
authentic-versus-forged image or factual truth label. Both samples contain
transformed copies of known archive previews, not unseen photos of the same
scene, and are from the narrow lunar mission domain. Selection is purposive,
not a random population sample; 12 independent source identities per split
cannot justify a general production threshold. The policy is offline only.
Public factual, visual, date and location verdicts still abstain.

### Measured run (2026-12-29 IST)

Actual CPU CLIP (pinned revision and cache, sentence-transformers 5.1.2,
transformers 4.57.3, torch 2.7.1+cpu) and fresh PostgreSQL 16.2/pgvector
migration head. Development-only calibration froze the strict floor
`0.9367506504058838`; the committed offline policy
`evals/benchmarks/nasa_apollo_origin_policy_v1.json` has SHA-256
`340b157334f7ac441046761a79d3274181097238e99f348bcb4d64ac94feb334`.
The holdout was then run separately using the frozen digest, with no
holdout-dependent retuning. Results:

| Split | Rank-one origin correct | Admitted positives | Correct / admitted | Wrong admitted | False matches when target absent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development (12) | 12/12 | 9/12 (75%) | 9/9 | 0 | 0/12 |
| New mission holdout (12) | 12/12 | 7/12 (58.3%) | 7/7 | 0 | 0/12 |

Each run rolled back to zero evidence sources and zero embedding cache
rows. This is encouraging for known-image source discovery but proves
neither a general false-match rate nor model reliability outside the sample.
Even assuming independent Bernoulli sampling, zero observed errors in 12
negatives still permits a one-sided 95% upper bound of about 22%; these
purposive related samples do not justify that sampling assumption. Do not
enable this experimental threshold at runtime; a larger cross-domain,
event-disjoint open-set benchmark and operational validation are needed.

JSON CLI result SHA-256 (including terminal newline):
development `9a90c16f06ae99678f6dde353abae109276cdfb19847a12e130436b1ca3b74c1`;
holdout `f972f0edae9fc81d598e03109e3c76a3e14cfcc3d2c0ed533d63831a25523f6d`.
Full fresh database regression: **322 passed**, 2 existing jsonschema
deprecation warnings.
