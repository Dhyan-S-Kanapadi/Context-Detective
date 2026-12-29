import hashlib
import io
import os
import uuid
from datetime import datetime,timedelta,timezone

import pytest
from PIL import Image
from sqlalchemy import delete,select

from app.db import session_factory
from app.embeddings import EmbeddingIdentity, TEXT_BATCH, embed_source
from app.evidence_storage import EvidenceStore
from app.models import EmbeddingCache,EvidenceEmbedding,EvidenceImage,EvidencePassage,EvidenceSource,Investigation,Job

DB=os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark=pytest.mark.skipif(not DB,reason="isolated PostgreSQL required")


class Provider:
    text_token_limit=77
    def __init__(self,nonce):
        self.identity=EmbeddingIdentity("batch-test",nonce,512,"v1")
        self.text_calls=[];self.image_calls=[];self.action=None
    def segment_text(self,text):return [text]
    def embed_texts(self,texts):
        self.text_calls.append(list(texts))
        if self.action:self.action()
        return [[1.0]+[0.0]*511 for _ in texts]
    def embed_images(self,images):
        self.image_calls.append([image.size for image in images])
        return [[1.0]+[0.0]*511 for _ in images]


@pytest.fixture
def fixture(tmp_path):
    factory=session_factory(DB)
    nonce=uuid.uuid4().hex
    owner="owner-"+nonce
    provider=Provider(nonce)
    store=EvidenceStore(str(tmp_path/"evidence"))
    with factory.begin() as session:
        source=EvidenceSource(source_identity=nonce,source_url="https://example.test/"+nonce,
                              title="synthetic",content_hash="a"*64,visibility="private",owner_scope=owner)
        session.add(source);session.flush();sid=source.id
    def seed_texts(texts):
        with factory.begin() as session:
            records=[EvidencePassage(source_id=sid,position=index,text=text,
                        content_hash=hashlib.sha256(text.encode()).hexdigest(),chunking_version="test")
                      for index,text in enumerate(texts)]
            session.add_all(records);session.flush()
            return [r.id for r in records]
    def seed_images(count=1):
        stream=io.BytesIO()
        Image.new("RGB",(8,8),"blue").save(stream,format="PNG")
        raw=stream.getvalue()
        keys=[]
        with factory.begin() as session:
            for _ in range(count):
                stage,digest,_=store.stage_bytes(raw)
                key=store.finalize(stage,digest);keys.append(key)
                session.add(EvidenceImage(source_id=sid,storage_key=key,content_hash=digest,
                                          mime_type="image/png",width=8,height=8))
        return keys
    def run(lease=None):
        return embed_source(factory,provider,store,nonce,"private",owner,lease=lease)
    def counts():
        with factory() as session:
            cache=session.scalars(select(EmbeddingCache).where(EmbeddingCache.revision==nonce)).all()
            links=session.scalars(select(EvidenceEmbedding).where(EvidenceEmbedding.cache_id.in_([r.id for r in cache]))).all()
            return len(cache),len(links)
    try:
        yield factory,provider,owner,sid,store,seed_texts,seed_images,run,counts
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.owner_scope==owner))
            session.execute(delete(EvidenceSource).where(EvidenceSource.id==sid))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision==nonce))
        factory.kw["bind"].dispose()


def test_batches_deduplicate_and_warm_reuse(fixture):
    _,p,owner,_,_,seed_texts,seed_images,run,counts=fixture
    texts=[f"unique-{i}-{owner}" for i in range(TEXT_BATCH+1)]
    seed_texts([texts[0],texts[0],*texts[1:]])
    seed_images(2)
    result=run()
    assert result["created"]==len(texts)+1 and result["reused"]==2
    assert len(p.text_calls)==2 and max(map(len,p.text_calls))<=TEXT_BATCH
    assert len(p.image_calls)==1 and len(p.image_calls[0])==1
    assert counts()==(len(texts)+1,len(texts)+3)
    before=(len(p.text_calls),len(p.image_calls))
    warm=run()
    assert warm["created"]==0 and warm["reused"]==len(texts)+3
    assert before==(len(p.text_calls),len(p.image_calls))
    assert counts()==(len(texts)+1,len(texts)+3)


@pytest.mark.parametrize("mode",["source_changed","passage_changed","wrong_owner","expired_lease"])
def test_no_stale_batch_links(fixture,mode):
    factory,p,owner,sid,_,seed_texts,_,run,counts=fixture
    ids=seed_texts(["original text"])
    lease=None
    if mode in {"wrong_owner","expired_lease"}:
        with factory.begin() as session:
            inv=Investigation(owner_scope="other-"+owner if mode=="wrong_owner" else owner,
                              claim="test",timezone="UTC",status="running")
            session.add(inv);session.flush();iid=inv.id
            session.add(Job(investigation_id=iid,state="running",attempt=1,lease_token=owner,
                            lease_expires_at=datetime.now(timezone.utc)+timedelta(seconds=60)))
        lease=(iid,owner)
    def mutate():
        with factory.begin() as session:
            if mode=="source_changed":session.get(EvidenceSource,sid).content_hash="b"*64
            elif mode=="passage_changed":
                row=session.get(EvidencePassage,ids[0]);row.text="altered";row.content_hash=hashlib.sha256(b"altered").hexdigest()
            elif mode=="expired_lease":session.get(Job,iid).lease_expires_at=datetime.now(timezone.utc)-timedelta(seconds=1)
    p.action=mutate
    try:
        with pytest.raises(ValueError,match="source .*changed|lease expired|owner changed"):
            run(lease)
        assert counts()==(0,0)
        if mode=="wrong_owner":assert not p.text_calls
    finally:
        if mode=="wrong_owner":
            with factory.begin() as session:session.execute(delete(Investigation).where(Investigation.id==iid))


def test_incomplete_batch_cannot_commit_partial_vectors(fixture):
    _,p,_,_,_,seed_texts,_,run,counts=fixture
    seed_texts(["one","two"])
    p.embed_texts=lambda texts:[[1.0]+[0.0]*511]
    with pytest.raises(ValueError,match="incomplete batch"):run()
    assert counts()==(0,0)


def test_corrupt_post_cache_image_is_not_relinked(fixture):
    _,p,_,_,store,_,seed_images,run,counts=fixture
    keys=seed_images(1)
    assert run()["created"]==1
    assert counts()==(1,1)
    (store.root/keys[0]).write_bytes(b"changed")
    with pytest.raises(ValueError,match="integrity"):run()
    assert len(p.image_calls)==1 and counts()==(1,1)


def test_oversized_or_hash_mismatched_passage_fails_preflight(fixture):
    factory,p,_,_,_,seed_texts,_,run,counts=fixture
    ids=seed_texts(["a"*1001])
    with pytest.raises(ValueError,match="text budget"):run()
    with factory.begin() as session:session.get(EvidencePassage,ids[0]).text="bad hash"
    with pytest.raises(ValueError,match="recorded hash"):run()
    assert not p.text_calls and counts()==(0,0)
