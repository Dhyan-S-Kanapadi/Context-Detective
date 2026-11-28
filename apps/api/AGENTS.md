# Backend guidance

Keep API routes thin; separate pipeline, provider, and storage concerns. Use typed models and explicit safe errors. Persist durable jobs before acknowledging accepted work, preserve stable evidence IDs and citation integrity, and use timeouts, request budgets, and bounded retries.

Embeddings and cache keys must be model/version-aware, with invalidation behavior considered. Add tests or evaluations with implementation; ordinary unit tests must not call external services. Record limitations and abstain safely when evidence is insufficient.
