# Project context

Context Detective investigates whether an image supports a claim or news caption. The intended path is request validation, a durable job, cache lookup, claim extraction, stored evidence retrieval, bounded web fallback, evidence ingestion/ranking, verification, citation validation, persistence, and a report.

Local development starts with FastAPI, PostgreSQL with pgvector, local files, replaceable providers, and a CLIP baseline adapter. AWS, S3, and production identity follow local integration. Search uses Tavily text search and SerpApi Lens; extraction uses HTTPX, Trafilatura, Pillow, and ImageHash. These providers and model access are unresolved until their milestones.

Guardrails belong at request validation and safe fetch boundaries. Cache records must retain provenance and are not independent evidence. Evaluations grow alongside retrieval and verification; they must distinguish stored, live, and cached paths.

Production authentication and identity-provider ownership are deployment decisions not implemented locally. The explicitly opt-in shared local development/test owner is blocked in all other environments; see API_SAFETY.md. No client-provided user ID is authentication.
