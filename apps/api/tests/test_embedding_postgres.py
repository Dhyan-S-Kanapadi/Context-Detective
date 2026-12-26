import hashlib
import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker

from app.embeddings import EmbeddingIdentity, cache_or_link, embed_source
from app.models import EmbeddingCache, EvidenceEmbedding, EvidencePassage, EvidenceSource

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="PostgreSQL test URL required")


def test_postgres_cache_reuse_and_idempotent_link():
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    identity = uuid.uuid4().hex
    provider = type("Provider", (), {"identity": EmbeddingIdentity("test-model", identity, 512, "test-v1")})()
    digest = uuid.uuid4().hex * 2
    with factory.begin() as session:
        source = EvidenceSource(source_url="https://example.test", source_identity=identity, title="test", content_hash=digest, visibility="private", owner_scope=identity)
        session.add(source); session.flush()
        passage = EvidencePassage(source_id=source.id, position=0, text="test", content_hash=digest, chunking_version="test")
        session.add(passage); session.flush()
        source_id, passage_id = source.id, passage.id
    try:
        for _ in range(2):
            with factory.begin() as session:
                cache_or_link(session, provider, digest, "text", [1.0] + [0.0] * 511, passage_id=passage_id, segment_index=0)
        with factory() as session:
            row = session.execute(select(EmbeddingCache).where(EmbeddingCache.cache_key == provider.identity.cache_key(digest, "text"))).scalar_one()
            assert len(row.vector) == 512
            assert len(session.execute(select(EvidenceEmbedding).where(EvidenceEmbedding.passage_id == passage_id)).scalars().all()) == 1
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id == source_id))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.cache_key == provider.identity.cache_key(digest, "text")))


def test_concurrent_cache_writers_share_one_entry():
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    identity = uuid.uuid4().hex
    provider = type("Provider", (), {"identity": EmbeddingIdentity("test-model", identity, 512, "test-v1")})()
    digest = uuid.uuid4().hex * 2
    key = provider.identity.cache_key(digest, "text")
    def insert_one():
        with factory.begin() as session:
            return cache_or_link(session, provider, digest, "text", [1.0] + [0.0] * 511).id
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            ids = list(pool.map(lambda _: insert_one(), range(2)))
        assert ids[0] == ids[1]
        with factory() as session:
            assert len(session.execute(select(EmbeddingCache).where(EmbeddingCache.cache_key == key)).scalars().all()) == 1
    finally:
        with factory.begin() as session:
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.cache_key == key))


def test_private_owner_isolation_and_resume(tmp_path):
    from app.evidence_storage import EvidenceStore
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    identity = uuid.uuid4().hex
    digest = uuid.uuid4().hex * 2
    class Provider:
        text_token_limit = 77
        calls = 0
        def __init__(self): self.identity = EmbeddingIdentity("test-model", identity, 512, "test-v1")
        def segment_text(self, text): return [text]
        def embed_texts(self, texts):
            self.calls += 1
            return [[1.0] + [0.0] * 511 for _ in texts]
    provider = Provider()
    with factory.begin() as session:
        source = EvidenceSource(source_url="https://example.test", source_identity=identity, title="test", content_hash=digest, visibility="private", owner_scope="owner-a")
        session.add(source); session.flush()
        session.add(EvidencePassage(source_id=source.id, position=0, text="private text", content_hash=digest, chunking_version="test"))
        source_id = source.id
    try:
        store = EvidenceStore(str(tmp_path / "storage"))
        with pytest.raises(ValueError, match="not visible"):
            embed_source(factory, provider, store, identity, "private", "owner-b")
        assert provider.calls == 0
        assert embed_source(factory, provider, store, identity, "private", "owner-a")["created"] == 1
        assert embed_source(factory, provider, store, identity, "private", "owner-a")["reused"] == 1
        assert provider.calls == 1
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id == source_id))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == identity))


def test_failed_partial_batch_resumes_without_recomputing_completed_segment(tmp_path):
    from app.evidence_storage import EvidenceStore

    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    identity = uuid.uuid4().hex
    first, second = f"first-{identity}", f"second-{identity}"
    class Provider:
        text_token_limit = 77
        def __init__(self):
            self.identity = EmbeddingIdentity("test-model", identity, 512, "test-v1")
            self.calls = []
            self.fail = True
        def segment_text(self, text): return [first, second]
        def embed_texts(self, texts):
            self.calls.extend(texts)
            if texts == [second] and self.fail:
                raise RuntimeError("injected inference failure")
            return [[1.0] + [0.0] * 511]
    provider = Provider()
    with factory.begin() as session:
        source = EvidenceSource(source_url="https://example.test", source_identity=identity, title="test", content_hash="a" * 64, visibility="private", owner_scope=identity)
        session.add(source); session.flush()
        passage = EvidencePassage(source_id=source.id, position=0, text=first + second, content_hash="b" * 64, chunking_version="test")
        session.add(passage); session.flush()
        source_id, passage_id = source.id, passage.id
    try:
        store = EvidenceStore(str(tmp_path / "storage"))
        with pytest.raises(RuntimeError, match="injected inference failure"):
            embed_source(factory, provider, store, identity, "private", identity)
        with factory() as session:
            links = session.execute(select(EvidenceEmbedding).where(EvidenceEmbedding.passage_id == passage_id)).scalars().all()
            assert len(links) == 1 and links[0].segment_index == 0
            failed_key = provider.identity.cache_key(hashlib.sha256(second.encode()).hexdigest(), "text")
            assert session.execute(select(EmbeddingCache).where(EmbeddingCache.cache_key == failed_key)).scalar_one_or_none() is None
        provider.fail = False
        result = embed_source(factory, provider, store, identity, "private", identity)
        assert (result["created"], result["reused"]) == (1, 1)
        assert provider.calls == [first, second, second]
        with factory() as session:
            assert len(session.execute(select(EvidenceEmbedding).where(EvidenceEmbedding.passage_id == passage_id)).scalars().all()) == 2
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id == source_id))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == identity))
