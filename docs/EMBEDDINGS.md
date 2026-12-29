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

## Bounded batched embedding and cache reuse

Source embedding now plans a bounded set of exact passage-segment and image
records. An embedding attempt accepts at most 200,000 total passage
characters, 300 passages, 1,000 characters per passage, 4,096 text segments
and 20 original images. These are explicit embedding-work limits, separate
from import storage limits (large imported articles must be prepared as
smaller evidence sources rather than silently truncated). Image batches
contain at most four records and 40 million total decoded pixels; each
original retains the 10 MiB stored-file bound. Text batches contain at most
16 segment references. Repeated compatible content hashes are inferred
once per cold batch; later batches and retries reuse cached results. CLIP
intentional pre-segmentation tokenization suppresses the long-input warning,
but every actual text-model input is checked against its 77-token limit
and oversized direct calls are rejected, not truncated.

At read and persistence boundaries the source's identity, owner, visibility,
version hash, exact relevant record fields and active, owner-matched lease
are verified. Before inference each passage text SHA-256 must match its
record; stored image originals are read through the bounded storage helper,
their actual bytes checked against recorded SHA-256, dimensions and MIME,
and the same validated decoded snapshot is supplied to inference.
Even warm-cache image links check original bytes rather than assuming a
cache hit proves the original is intact. The image snapshot uses the
trusted local storage model, not protection against a hostile concurrent
writer changing files after validation.

Inference happens outside the write transaction. Before linking, the
source and relevant record rows are locked and rechecked along with the
lease. Entire batch output count and finite nonzero normalized dimensions
are validated before writing any of that batch's results. Existing cached
vectors and identity fields are revalidated. Bulk PostgreSQL upserts use
sorted cache keys and existing unique constraints; if competing workers
compute a cache vector, one compatible row wins. Links remain idempotent
under the original uniqueness rules. Each independently completed batch
commits, so a later failed batch can be resumed with the completed cache
entries rather than recomputing them. Counts `created`/ `reused` represent
unique cache misses inferred and remaining segment/image references;
a concurrent cache writer can win before persistence. This is not an
atomic whole-source transaction or a guarantee of one inference globally.

Cache keys and compatible model space are unchanged. The cache remains
content-addressed and shared internally across sources; owner/visibility
checks gate the actual evidence records and links, and the API does not
expose cache entries. Cross-tenant timing side channels and retention policy
still need production assessment. Per-source budgets and finite batch
sizes constrain work, but cannot provide a hard model process timeout or
a global concurrent request budget. A rejected source currently fails
closed; it is not considered successfully embedded.

### Real cold/warm benchmark (2026-12-29)

The opt-in `tests/embedding_batch_benchmark.py` runs the exact SHA-pinned
previous source implementation and new batching implementation on the same
CPU CLIP/PG runtime and fixed synthetic source: 22 text references (20 unique),
one 32x32 synthetic PNG, 21 unique cache entries and 23 links. Model startup
is excluded, an initial model warm-up is outside timing, and the two trials
alternate implementation order. It requires an explicitly disposable empty
loopback `context_smoke_*` database and hash-pinned baseline Python file
from the preceding review checkpoint (SHA-256
`d0bcf335c7725e653aba7676f590d021a3265c37e77ca98fbfde7bc4c97038ff`).
Use the actual verified prior revision's `apps/api/app/embeddings.py` from
Git (the exact contents are in the preceding 18-commit checkpoint). From
`apps/api`:

```bash
python tests/embedding_batch_benchmark.py \
  --baseline /path/to/verified-prior-embeddings.py \
  --model-cache ../../models/clip-cache --confirm-disposable
```

| Trial | Prior cold | Batched cold | Prior warm | Batched warm |
| --- | ---: | ---: | ---: | ---: |
| 1 (prior first) | 2.1517 s | 1.2223 s | 0.6177 s | 0.2001 s |
| 2 (batched first) | 1.6959 s | 0.9902 s | 0.2813 s | 0.1151 s |

Cold text-model invocation count fell from **20 to 2** in both trials;
warm runs made zero text/image-model calls. Image inference was one call
in every cold run. All repetitions produced the same cache keys/link counts;
minimum cosine agreement of corresponding vectors between implementations
was 0.9999999999999578 in both trials. Cold source embedding was about
1.7–1.8x faster; warm source re-link about 2.4–3.1x faster on this narrow
same-process CPU benchmark. These timings are not production latency,
concurrent capacity, or fact-verification accuracy measurements.

Benchmark result JSON SHA-256:
`b965a681df456c25cd0e9073382ae627e8de26425511ceca6341e340e65a3438`.
Fresh PostgreSQL regression at migration `0007_text_search_consent`:
**421 passed**, 2 existing jsonschema deprecation warnings.

After batching, the exact public-evidence offline smoke was rerun with
the pinned NASA preview and Wikimedia revision capture: API investigation
completed, both archive/revision citations present, 32 real CLIP cache rows,
same original image-byte diagnostic, article-original hash verified and
local NLI proposal persisted. No provider network call from the smoke;
public verdict remained `insufficient_evidence`. No long-input warning
occurred at pre-segmentation. This is a real workflow regression, not a
general accuracy or throughput claim.
