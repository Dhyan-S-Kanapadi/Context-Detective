import hashlib
import io
import json
import os
import uuid
from datetime import datetime,timedelta,timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete,select

from app.db import session_factory
from app.embeddings import EmbeddingIdentity,cache_or_link
from app.local_ocr import OcrIdentity,OcrResult
from app.main import Settings,create_app
from app.models import EmbeddingCache,EvidenceArtifact,EvidencePassage,EvidenceSource,Investigation,Job
from app.worker import DefaultRunner, claim_job, finish_job
from test_local_ocr import installed_ocr,screenshot

DB=os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark=pytest.mark.skipif(not DB,reason="isolated PostgreSQL required")


def test_real_ocr_worker_retrieves_only_visible_sources_and_never_discloses_ocr(tmp_path):
    model=installed_ocr()
    factory=session_factory(DB)
    nonce=uuid.uuid4().hex
    claim="Original public caption "+nonce
    captured=[]
    sent=[]
    # Separate deterministic embeddings make the OCR retrieval easy to inspect
    # without requiring CLIP inference for this integration test.
    e1=[1.0,0.0]+[0.0]*510;e2=[0.0,1.0]+[0.0]*510
    class Provider:
        identity=EmbeddingIdentity("ocr-worker-test",nonce,512,"v1")
        def segment_text(self,text):return [text]
        def embed_texts(self,texts):
            captured.extend(texts)
            return [e2 if "PRIVATE SCREENSHOT TEXT" in text else e1 for text in texts]
    provider=Provider()
    owner="local-development-user"
    sources=[]
    with factory.begin() as session:
        for who,title,vector in [(owner,"claim candidate",e1),(owner,"OCR contextual candidate",e2),
                                  ("other-"+nonce,"other owner's secret",e2)]:
            text=title+" "+nonce
            digest=hashlib.sha256(text.encode()).hexdigest()
            source=EvidenceSource(source_identity=uuid.uuid4().hex,source_url="https://example.test/"+uuid.uuid4().hex,
                title=title,content_hash=digest,visibility="private",owner_scope=who)
            session.add(source);session.flush();sources.append(source.id)
            passage=EvidencePassage(source_id=source.id,position=0,text=text,content_hash=digest,chunking_version="test")
            session.add(passage);session.flush()
            cache_or_link(session,provider,digest,"text",vector,passage_id=passage.id,segment_index=0)
    iid=None
    try:
        app=create_app(Settings("test","127.0.0.1",8000,DB,True,str(tmp_path/"uploads")))
        with screenshot() as image:
            stream=io.BytesIO();image.save(stream,format="PNG")
        raw=stream.getvalue()
        with TestClient(app) as client:
            created=client.post("/api/v1/investigations",data={"claim":claim},
                                files={"image":("screenshot.png",raw,"image/png")})
            assert created.status_code==202
            iid=uuid.UUID(created.json()["investigation_id"])
            with factory() as session:
                _,token,_=claim_job(session,lease_seconds=120)
            def discovery(query,owner_scope,investigation_id,token):
                sent.append(query)
                return None
            runner=DefaultRunner(factory,provider,str(tmp_path/"uploads"),discovery=discovery,
                                  context_report=True,ocr_provider=model)
            report,error=runner.run(iid,token)
            assert error is None and report["verdict"]=="insufficient_evidence"
            assert sent==[claim] and "PRIVATE SCREENSHOT TEXT" in captured
            assert "PRIVATE SCREENSHOT TEXT" not in json.dumps(report)
            assert any("Local OCR extracted" in value for value in report["limitations"])
            with factory() as session:
                assert finish_job(session,iid,token,report,error)
            assert client.get(f"/api/v1/investigations/{iid}").json()["status"]=="completed"
        with factory() as session:
            artifacts={r.kind:r.payload for r in session.scalars(select(EvidenceArtifact).where(
                EvidenceArtifact.investigation_id==iid)).all()}
            ocr=artifacts["upload_ocr"]
            assert ocr["text"]=="PRIVATE SCREENSHOT TEXT"
            assert ocr["upload_sha256"]==hashlib.sha256(raw).hexdigest() and ocr["attempt"]==1
            assert ocr["engine"]["traineddata_sha256"]==model.identity.traineddata_sha256
            hits=artifacts["ocr_retrieval"]["candidates"]
            ids={r["source_id"] for r in hits}
            assert str(sources[1]) in ids and str(sources[2]) not in ids
    finally:
        with factory.begin() as session:
            if iid:session.execute(delete(Investigation).where(Investigation.id==iid))
            session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(sources)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision==nonce))


@pytest.mark.parametrize("mode",["expired","changed","timeout"])
def test_ocr_stale_job_never_commits_or_timeout_preserves_claim_context(tmp_path,mode):
    factory=session_factory(DB)
    nonce=uuid.uuid4().hex
    app=create_app(Settings("test","127.0.0.1",8000,DB,True,str(tmp_path/"uploads")))
    with screenshot() as image:
        stream=io.BytesIO();image.save(stream,format="PNG")
    iid=None
    try:
        with TestClient(app) as client:
            response=client.post("/api/v1/investigations",data={"claim":"synthetic-"+nonce},
                                 files={"image":("screenshot.png",stream.getvalue(),"image/png")})
            iid=uuid.UUID(response.json()["investigation_id"])
        class Provider:
            identity=EmbeddingIdentity("ocr-lease-test",nonce,512,"v1")
            def segment_text(self,text):return [text]
            def embed_texts(self,texts):return [[1.0]+[0.0]*511 for _ in texts]
        class Ocr:
            identity=OcrIdentity("tesseract","5.5.0","eng","a"*64)
            def recognize(self,image):
                if mode=="timeout":return OcrResult("timeout")
                with factory.begin() as session:
                    if mode=="expired":session.get(Job,iid).lease_expires_at=datetime.now(timezone.utc)-timedelta(seconds=1)
                    else:session.get(Investigation,iid).claim="changed-input"
                return OcrResult("recognized","private",False,1200,300)
        with factory() as session:
            _,token,_=claim_job(session,lease_seconds=120)
        report,error=DefaultRunner(factory,Provider(),str(tmp_path/"uploads"),context_report=True,ocr_provider=Ocr()).run(iid,token)
        with factory() as session:
            rows=session.scalars(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id==iid)).all()
        if mode=="timeout":
            assert error is None and report["verdict"]=="insufficient_evidence"
            assert any("did not obtain usable" in s for s in report["limitations"])
            assert next(r.payload for r in rows if r.kind=="upload_ocr")["status"]=="timeout"
            assert not any(r.kind=="ocr_retrieval" for r in rows)
        else:
            assert report is None and not rows
    finally:
        with factory.begin() as session:
            if iid:session.execute(delete(Investigation).where(Investigation.id==iid))
