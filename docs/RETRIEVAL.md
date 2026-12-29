# Stored evidence retrieval

`app.retrieval.retrieve_evidence` accepts a database session, trusted owner
scope, exact embedding identity, normalized query vector (normalized by the
service), optional query text, and a limit from 1 to 50. It returns visible
passages and images with source provenance and reciprocal-rank-fusion scores.
Public evidence is visible to everyone; private evidence is visible only to its
matching owner. The caller must establish the trusted owner scope.

PostgreSQL full-text search ranks passage text; pgvector cosine distance ranks
compatible text and image embeddings. Each stream contributes reciprocal rank
`1 / (60 + rank)`. Matching requires exact model, revision, preprocessing
version, and dimension. Vector streams select the nearest embedding per passage
or image before applying their candidate limits, so repeated segments of the
same record do not consume multiple candidate slots. This uses a PostgreSQL
window operation and may add sorting work for large evidence collections.
Optionally, `query_image_vector` adds image-to-passage and image-to-image
ranking streams in the same model space. This changes fusion weights and has
not been evaluated as a real-world quality improvement.
In a handcrafted three-image test, first-place matches in different streams
tied and both ranked ahead of a candidate placed second in both streams. The
tie-break is deterministic by identifier, not a confidence judgment.

This is an internal service, not a verification verdict. Set
`CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED=true` for the worker only after
installing the embeddings extra and configuring its upload directory and model
cache. The opt-in worker saves candidate IDs internally and reports
`pipeline_not_implemented` by default. The separate opt-in context-report flag
can return an explicit abstention with provenance-bound context; see
[`VERIFICATION.md`](VERIFICATION.md). For a long claim it embeds all CLIP segments in
batches of up to 16 and averages their normalized vectors; averaging can obscure
details, so the artifact records this limitation. No model is loaded by default.
Set `CONTEXT_DETECTIVE_IMAGE_QUERY_ENABLED=true` alongside stored retrieval to
embed the uploaded image locally and include it in retrieval. This flag defaults
to false, does not send the image to an external provider, and requires the
same embedding model for the query and stored evidence. Image discovery through
SerpApi is a separate operation.

The PostgreSQL synthetic sanity evaluation contains three manually constructed
orthogonal-vector queries and achieved recall@1 of 3/3. It is not a real-world
quality benchmark. A real-CLIP synthetic worker smoke test embedded a text and
image, persisted them in PostgreSQL, retrieved both candidates for a leased
investigation, and ended with `pipeline_not_implemented` and no verdict. Run
On 2026-12-26 the smoke was repeated with image-query retrieval enabled using
the locally cached pinned CLIP model, offline, and isolated PostgreSQL. It
created two evidence embeddings and retrieved the synthetic image candidate
with contributions from both text and image query streams; no verdict was made.
This demonstrates wiring, not retrieval quality. Run
`python tests/retrieval_worker_clip_smoke.py` with `POSTGRES_TEST_DATABASE_URL`
pointing at an isolated migrated test database and optionally
`CLIP_TEST_MODEL_CACHE` pointing at the pinned model cache. It cleans up its
source and investigation but retains potentially shared cache rows.
An additional PostgreSQL synthetic case uses overlapping flood descriptions,
different event dates, and another owner's matching private evidence. On
2026-12-24 the desired visible source ranked 1 of 3 returned results, with zero
private-source leaks. These handcrafted vectors and labels test wiring and
filtering only; they do not measure real-world retrieval quality.
There is no approximate index. Candidate limits are bounded, so a source with
many distinct passages can still reduce result diversity.
Similarity does not establish factual support.

## Independent image-origin candidates

When the existing opt-in local image-query worker path is enabled, it now
also searches image embeddings independently of claim text. The PostgreSQL
query keeps the nearest compatible stored image per visible source before
applying the bounded candidate limit; ties sort deterministically by image,
cache and source IDs. Incompatible model/revision/preprocessing/modality, stale embedding content hashes, and another owner's private records are excluded. The score is cosine similarity,
not the existing hybrid reciprocal-rank score, a confidence or a verdict.

Once discovery is complete, the current worker attempt records a separate
`image_origin_candidates` artifact under its checked lease, with model
identity, attempt, source/image IDs and cosine similarities. The job lease
and captured owner/upload metadata are checked before retrieval; the lease
is checked again after the query. The image embedding comes from the same
decoded snapshot already verified against the uploaded asset. No other image
is sent to inference. This does not enable external image search.

The existing stored/fused and web retrieval artifacts remain unchanged.
For opt-in context reporting, the worker interleaves the fused and independent
image streams, removes identical records, and prefers the independent nearest
image over a different fused image from the same source. The bounded report
continues resolving candidates against current visible records, checking actual
original bytes and abstaining. A nearby vector is never proof of original
byte identity, scene/date/location or claim truth. Public report format is
unchanged; a limitation explicitly distinguishes independent visual
candidates. No image query means the original text path remains unchanged.

The source-grouped exact query may be expensive on a large corpus; ANN
indexing and representative latency/quality evaluation remain pending.
