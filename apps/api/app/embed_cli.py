"""Embed imported evidence using a local, lazily loaded CLIP model."""
import argparse
import json
import logging
import os

from sqlalchemy import select

from .db import session_factory
from .embeddings import ClipProvider, EmbeddingCache, embed_source
from .evidence_storage import EvidenceStore
from .models import EvidenceEmbedding, EvidenceImage, EvidencePassage, EvidenceSource


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"), required=os.getenv("DATABASE_URL") is None)
    parser.add_argument("--storage-root", required=True)
    parser.add_argument("--visibility", required=True, choices=("public", "private"))
    parser.add_argument("--owner")
    parser.add_argument("--source-identity")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--model-cache", default=os.getenv("HF_HOME"))
    args = parser.parse_args(argv)
    if args.visibility == "private" and not args.owner:
        parser.error("private scope requires --owner")
    if args.limit < 1 or args.limit > 100:
        parser.error("--limit must be between 1 and 100")
    factory = session_factory(args.database_url)
    if args.inspect:
        with factory() as session:
            source_ids = select(EvidenceSource.id).where(EvidenceSource.visibility == args.visibility, EvidenceSource.owner_scope == args.owner)
            passage_ids = select(EvidencePassage.id).where(EvidencePassage.source_id.in_(source_ids))
            image_ids = select(EvidenceImage.id).where(EvidenceImage.source_id.in_(source_ids))
            cache_ids = select(EvidenceEmbedding.cache_id).where((EvidenceEmbedding.passage_id.in_(passage_ids)) | (EvidenceEmbedding.image_id.in_(image_ids)))
            rows = session.execute(select(EmbeddingCache.model, EmbeddingCache.revision, EmbeddingCache.dimension, EmbeddingCache.modality).where(EmbeddingCache.id.in_(cache_ids)).distinct()).all()
        print(json.dumps([dict(row._mapping) for row in rows])); return 0
    offline = os.getenv("CONTEXT_DETECTIVE_OFFLINE_EVIDENCE_ENABLED", "false").lower() == "true"
    verified_cache = os.getenv("CONTEXT_DETECTIVE_VERIFIED_CLIP_CACHE") if offline else None
    if offline and (not verified_cache or os.getenv("HF_HUB_OFFLINE") != "1"
                    or os.getenv("TRANSFORMERS_OFFLINE") != "1"):
        parser.error("offline embedding requires the verified local cache and offline settings")
    provider = ClipProvider(cache_folder=args.model_cache, verified_local_cache=verified_cache)
    store = EvidenceStore(args.storage_root, create=False)
    with factory() as session:
        query = select(EvidenceSource.source_identity).where(EvidenceSource.visibility == args.visibility, EvidenceSource.owner_scope == args.owner)
        if args.source_identity: query = query.where(EvidenceSource.source_identity == args.source_identity)
        identities = list(session.execute(query.limit(args.limit)).scalars())
    summary = {"created": 0, "reused": 0, "failed": 0}
    for identity in identities:
        try:
            result = embed_source(factory, provider, store, identity, args.visibility, args.owner)
            for key in summary: summary[key] += result[key]
        except Exception:
            logging.exception("Embedding source failed")
            summary["failed"] += 1
    print(json.dumps(summary)); return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
