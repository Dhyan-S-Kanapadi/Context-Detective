"""Embed imported evidence using a local, lazily loaded CLIP model."""
import argparse
import json
import os

from sqlalchemy import select

from .db import session_factory
from .embeddings import ClipProvider, EmbeddingCache, embed_source
from .evidence_storage import EvidenceStore
from .models import EvidenceSource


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
    factory = session_factory(args.database_url)
    if args.inspect:
        with factory() as session:
            rows = session.execute(select(EmbeddingCache.model, EmbeddingCache.revision, EmbeddingCache.dimension, EmbeddingCache.modality).distinct()).all()
        print(json.dumps([dict(row._mapping) for row in rows])); return 0
    provider, store = ClipProvider(cache_folder=args.model_cache), EvidenceStore(args.storage_root, create=False)
    with factory() as session:
        query = select(EvidenceSource.source_identity).where(EvidenceSource.visibility == args.visibility, EvidenceSource.owner_scope == args.owner)
        if args.source_identity: query = query.where(EvidenceSource.source_identity == args.source_identity)
        identities = list(session.execute(query.limit(args.limit)).scalars())
    summary = {"created": 0, "reused": 0, "failed": 0}
    for identity in identities:
        result = embed_source(factory, provider, store, identity, args.visibility, args.owner)
        for key in summary: summary[key] += result[key]
    print(json.dumps(summary)); return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
