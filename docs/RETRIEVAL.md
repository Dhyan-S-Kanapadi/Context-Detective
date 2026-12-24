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
version, and dimension. Segment hits are deduplicated by evidence record.

This is an internal service, not a verification verdict. The worker is not yet
wired to it; there is no quality benchmark or approximate index. Candidate
limits are bounded, so a source with many segments can reduce result diversity.
Similarity does not establish factual support.
