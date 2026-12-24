"""Opt-in real CLIP/PostgreSQL smoke; uses only temporary synthetic evidence."""
import hashlib
import os
import tempfile
import uuid
from pathlib import Path

from PIL import Image
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker

from app.embeddings import ClipProvider, embed_source
from app.evidence_storage import EvidenceStore
from app.models import EmbeddingCache, EvidenceImage, EvidencePassage, EvidenceSource


def main():
    factory = sessionmaker(bind=create_engine(os.environ["POSTGRES_TEST_DATABASE_URL"]), expire_on_commit=False)
    provider = ClipProvider(cache_folder="/tmp/clip-model-cache")
    identity = "clip-smoke-" + uuid.uuid4().hex[:16]
    text = "A red square " + identity
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        image = root / "synthetic.png"
        Image.new("RGB", (8, 8), (int(identity[-2:], 16), int(identity[-4:-2], 16), int(identity[-6:-4], 16))).save(image)
        store = EvidenceStore(str(root / "storage"))
        staged, digest, _ = store.stage(image)
        key = store.finalize(staged, digest)
        with factory.begin() as session:
            source = EvidenceSource(source_identity=identity, source_url="https://example.test/synthetic", title="Synthetic CLIP smoke", content_hash=digest, visibility="private", owner_scope=identity)
            session.add(source); session.flush()
            session.add(EvidencePassage(source_id=source.id, position=0, text=text, content_hash=hashlib.sha256(text.encode()).hexdigest(), chunking_version="smoke"))
            session.add(EvidenceImage(source_id=source.id, storage_key=key, content_hash=digest, mime_type="image/png", width=8, height=8))
            source_id = source.id
        try:
            first = embed_source(factory, provider, store, identity, "private", identity)
            provider.embed_texts = lambda *_: (_ for _ in ()).throw(AssertionError("unexpected text inference"))
            provider.embed_images = lambda *_: (_ for _ in ()).throw(AssertionError("unexpected image inference"))
            second = embed_source(factory, provider, store, identity, "private", identity)
            assert first["created"] == 2 and second["reused"] == 2
            with factory() as session:
                rows = session.query(EmbeddingCache).filter_by(model=provider.identity.model, revision=provider.identity.revision).all()
                assert len(rows) >= 2
                assert all(len(row.vector) == 512 and abs(sum(float(v) ** 2 for v in row.vector) - 1) < 1e-4 for row in rows)
            print("real CLIP: 512 dimensions; first created=2; repeat reused=2; PostgreSQL fresh-session vectors normalized")
        finally:
            with factory.begin() as session:
                session.execute(delete(EvidenceSource).where(EvidenceSource.id == source_id))
                session.execute(delete(EmbeddingCache).where(EmbeddingCache.model == provider.identity.model, EmbeddingCache.revision == provider.identity.revision, EmbeddingCache.content_hash == hashlib.sha256(text.encode()).hexdigest()))


if __name__ == "__main__":
    main()
