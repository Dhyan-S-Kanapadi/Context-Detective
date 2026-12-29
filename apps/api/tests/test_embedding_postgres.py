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
        session.add(EvidencePassage(source_id=source.id, position=0, text="private text", content_hash=hashlib.sha256(b"private text").hexdigest(), chunking_version="test"))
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


def test_failed_partial_batch_resumes_without_recomputing_completed_batch(tmp_path):
    from app.evidence_storage import EvidenceStore
    from app.embeddings import TEXT_BATCH
    factory=sessionmaker(bind=create_engine(DATABASE_URL),expire_on_commit=False)
    identity=uuid.uuid4().hex
    segments=[f"{index}-{identity}" for index in range(TEXT_BATCH+1)]
    text=" ".join(segments)
    class Provider:
        text_token_limit=77
        def __init__(self):self.identity=EmbeddingIdentity("test-model",identity,512,"test-v1");self.calls=[];self.fail=True
        def segment_text(self,text):return segments
        def embed_texts(self,texts):
            self.calls.append(list(texts))
            if texts==segments[-1:] and self.fail:raise RuntimeError("injected inference failure")
            return [[1.0]+[0.0]*511 for _ in texts]
    provider=Provider()
    with factory.begin() as session:
        source=EvidenceSource(source_url="https://example.test",source_identity=identity,title="test",content_hash="a"*64,visibility="private",owner_scope=identity)
        session.add(source);session.flush()
        passage=EvidencePassage(source_id=source.id,position=0,text=text,content_hash=hashlib.sha256(text.encode()).hexdigest(),chunking_version="test")
        session.add(passage);session.flush()
        source_id,passage_id=source.id,passage.id
    try:
        store=EvidenceStore(str(tmp_path/"storage"))
        with pytest.raises(RuntimeError,match="injected inference failure"):
            embed_source(factory,provider,store,identity,"private",identity)
        with factory() as session:
            links=session.scalars(select(EvidenceEmbedding).where(EvidenceEmbedding.passage_id==passage_id)).all()
            assert len(links)==TEXT_BATCH and {row.segment_index for row in links}==set(range(TEXT_BATCH))
            failed_key=provider.identity.cache_key(hashlib.sha256(segments[-1].encode()).hexdigest(),"text")
            assert session.scalar(select(EmbeddingCache).where(EmbeddingCache.cache_key==failed_key)) is None
        provider.fail=False
        result=embed_source(factory,provider,store,identity,"private",identity)
        assert (result["created"],result["reused"])==(1,TEXT_BATCH)
        assert provider.calls==[segments[:TEXT_BATCH],segments[-1:],segments[-1:]]
        with factory() as session:
            assert len(session.scalars(select(EvidenceEmbedding).where(EvidenceEmbedding.passage_id==passage_id)).all())==TEXT_BATCH+1
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id==source_id))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision==identity))
