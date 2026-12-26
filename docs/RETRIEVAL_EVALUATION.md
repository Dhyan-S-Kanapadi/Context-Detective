# Local retrieval evaluation

The evaluation command measures stored text-only or multimodal retrieval against
a user-supplied, labeled JSON file and an existing PostgreSQL evidence database.
It does not evaluate web discovery, verdicts, or real-world quality by itself.
Curate and label representative cases separately, preserve
dataset provenance, and keep image/event families separated across splits.
Do not treat synthetic fixtures as a real-world benchmark.

Each case contains a query, a trusted owner scope (`null` for public-only), and
one or more expected source UUIDs already present in the database:

```json
[
  {
    "query": "a separately authored evaluation query",
    "owner_scope": null,
    "expected_source_ids": ["00000000-0000-4000-8000-000000000001"]
  }
]
```

The UUID above is a format example, not a real evidence record. Keep actual
datasets, owner identifiers and labels out of Git unless explicitly approved.
The dataset is limited to 1 MB, 1,000 cases and 100 expected IDs per case.

From `apps/api`, set `DATABASE_URL` locally and run:

```powershell
python -m app.retrieval_eval --dataset "<local-cases.json>" --model-cache "<local-clip-cache>" --limit 10
```

For multimodal cases, add an `image_path` field to **every** case, containing a
relative path under an explicit local image root, and add the option
`--image-root "<local-image-root>"`. Text-only and multimodal cases must be evaluated in
separate runs; the output identifies the query mode. Images are read locally,
never uploaded by this command. PNG, JPEG and WebP are supported, with a 10 MiB
encoded size limit and 40 million decoded pixels. Absolute paths, traversal and
symlinks resolving outside the selected root are rejected. Use a trusted,
stable image directory: the path check is not a defense against another process
concurrently replacing files or symlinks during evaluation.

The command requires already-cached pinned CLIP weights and forces offline model
loading. Expected IDs are used only after retrieval for scoring; only the query
and trusted owner scope, plus an image embedding for multimodal cases, are supplied to retrieval. The output contains aggregate
counts, macro recall@k, MRR@k and model identity, not queries, owner scopes or
source IDs. Recall is the fraction of expected source IDs found, averaged across
cases. MRR uses the first expected source's rank after deduplicating returned
evidence by source. Since the underlying limit applies to evidence records
before source deduplication, fewer than k distinct sources may be evaluated.
All expected sources must be visible to the supplied owner and compatible with
the selected model where vector retrieval is needed; otherwise the measured
score reflects those configuration differences too.

The CLI has synthetic unit and PostgreSQL integration tests. No representative
labeled dataset or real-world retrieval score is supplied by this repository.
On 2026-12-26 a temporary one-case synthetic smoke using real cached CLIP and
isolated PostgreSQL returned recall@10 = 1.0 and MRR@10 = 1.0. It verifies the
evaluation wiring only and is not a real-world quality benchmark. The smoke
reuses the real provider already loaded by `tests/retrieval_worker_clip_smoke.py`.
The same smoke subsequently ran one synthetic multimodal case against real CLIP
and PostgreSQL, with recall@10 and MRR@10 of 1.0; this is also only a wiring check.
