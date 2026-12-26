# Local CLIP embeddings

Install the optional local provider without sending evidence to an external
inference API:

```powershell
cd apps/api
python -m pip install -e ".[embeddings,dev]"
```

The provider is `sentence-transformers/clip-ViT-B-32` pinned to revision
`afe976e3f4ea04b633edb0089a7e5088ddbe9212`, with 512-dimensional normalized
vectors. Set `HF_HOME` (or pass `--model-cache`) to an ignored persistent model
cache. Loading is lazy and CPU-first; normal API startup never downloads model
weights.

```powershell
python -m app.embed_cli --database-url $env:DATABASE_URL --storage-root <evidence-storage-root> --visibility public --source-identity <source-id>
python -m app.embed_cli --database-url $env:DATABASE_URL --storage-root <evidence-storage-root> --visibility public --inspect
```

The CLI embeds a bounded source batch, reports created/reused/failed counts,
and restricts scope through trusted visibility/owner options. Text is segmented
before CLIP encoding using its 77-token context budget (including special
tokens), using tokenizer offsets and verifying each segment; original passages are retained. CLIP remains best suited to concise
descriptions and image-text matching, not detailed long-document retrieval.

Cache identity includes content hash, modality, model, immutable revision, and
preprocessing version. Cache rows are reusable computations only: evidence
associations remain source-scoped, preserving owner/visibility boundaries.
Automatic retrieval, ANN indexing, and worker integration are out of scope.

Verification on 2026-12-24: `pytest -q -p no:cacheprovider tests` passed 44
tests against isolated PostgreSQL. `python tests/clip_smoke.py` with
`POSTGRES_TEST_DATABASE_URL` set to the isolated database loaded the pinned
model on CPU, persisted image and text vectors, verified 512 dimensions and
normalization in a fresh session, and reused both vectors with inference disabled.
