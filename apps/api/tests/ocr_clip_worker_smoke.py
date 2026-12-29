"""Actual English Tesseract, CLIP, NLI and PostgreSQL on a synthetic screenshot.

No external providers, no user data. Explicit isolated loopback DB only.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import uuid

from fastapi.testclient import TestClient
from PIL import Image,ImageDraw,ImageFont
from sqlalchemy import func,select

from app.db import session_factory
from app.embeddings import ClipProvider,embed_source
from app.evidence_storage import EvidenceStore
from app.local_nli import LocalNliProvider
from app.local_ocr import LocalTesseract
from app.main import Settings,create_app
from app.models import EvidenceArtifact,EvidencePassage,EvidenceSource,EmbeddingCache,Investigation,Job,UploadedAsset
from app.visual_retrieval_benchmark import verify_clip_cache
from app.worker import DefaultRunner,claim_job,finish_job
from production_process_smoke import require_loopback_disposable

TEXT="ORBITAL TEST MESSAGE"
CLAIM="This synthetic screenshot contains a test headline."


def run(args):
    if not __debug__:raise ValueError("smoke assertions required")
    url=os.environ["DATABASE_URL"]
    require_loopback_disposable(url,args.confirm_disposable)
    factory=session_factory(url)
    with factory() as session:
        for table in (Investigation,Job,UploadedAsset,EvidenceSource,EmbeddingCache):
            if session.scalar(select(func.count()).select_from(table)):
                raise ValueError("database is occupied")
    root=Path(args.work_dir).resolve();root.mkdir(parents=True,exist_ok=False)
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    verify_clip_cache(args.model_cache)
    provider=ClipProvider(cache_folder=args.model_cache)
    nli=LocalNliProvider(args.nli_model)
    ocr=LocalTesseract()
    store=EvidenceStore(str(root/"evidence"))
    context="A synthetic demonstration card is labeled ORBITAL TEST MESSAGE."
    digest=hashlib.sha256(context.encode()).hexdigest()
    identity=uuid.uuid4().hex
    with factory.begin() as session:
        source=EvidenceSource(source_identity=identity,source_url="https://example.invalid/synthetic-ocr-demo",
              title="Synthetic OCR demo",content_hash=digest,visibility="public")
        session.add(source);session.flush();sid=source.id
        session.add(EvidencePassage(source_id=sid,position=0,text=context,content_hash=digest,chunking_version="synthetic"))
    embed_source(factory,provider,store,identity,"public",None)
    with Image.new("RGB",(1200,300),"white") as image:
        draw=ImageDraw.Draw(image)
        draw.text((40,80),TEXT,font=ImageFont.load_default(size=64),fill="black")
        stream=io.BytesIO();image.save(stream,format="PNG")
    raw=stream.getvalue()
    app=create_app(Settings("test","127.0.0.1",8000,url,True,str(root/"uploads")))
    with TestClient(app) as client:
        response=client.post("/api/v1/investigations",data={"claim":CLAIM},
                             files={"image":("synthetic.png",raw,"image/png")})
        assert response.status_code==202
        iid=uuid.UUID(response.json()["investigation_id"])
        with factory() as session:
            claimed=claim_job(session,lease_seconds=180)
        assert claimed and claimed[0]==iid
        runner=DefaultRunner(factory,provider,str(root/"uploads"),evidence_store=store,
                             use_image_query=True,context_report=True,
                             verification_provider=nli,ocr_provider=ocr)
        report,error=runner.run(iid,claimed[1]);assert error is None
        with factory() as session:assert finish_job(session,iid,claimed[1],report,error)
        final=client.get(f"/api/v1/investigations/{iid}").json()
        assert final["status"]=="completed" and final["report"]["verdict"]=="insufficient_evidence"
        assert final["report"]["evidence"][0]["source_url"]=="https://example.invalid/synthetic-ocr-demo"
        with factory() as session:
            artifacts={a.kind:a.payload for a in session.scalars(select(EvidenceArtifact).where(
                EvidenceArtifact.investigation_id==iid)).all()}
        assert artifacts["upload_ocr"]["text"]==TEXT
        assert artifacts["upload_ocr"]["upload_sha256"]==hashlib.sha256(raw).hexdigest()
        assert any(hit["source_id"]==str(sid) for hit in artifacts["ocr_retrieval"]["candidates"])
        assert "verification_proposal" in artifacts
    return {"status":"completed","OCR_exact_synthetic_text":True,"OCR_engine":ocr.identity.version,
            "OCR_language_model_sha256":ocr.identity.traineddata_sha256,
            "real_clip_local_OCR_retrieval":True,"real_nli_artifact":True,
            "upload_hash_verified":True,"network_calls":False,"verdict":"insufficient_evidence",
            "scope":"synthetic OCR and model wiring smoke, not real-world accuracy"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("model-cache","nli-model","work-dir"):
        parser.add_argument("--"+field,required=True)
    parser.add_argument("--confirm-disposable",action="store_true")
    args=parser.parse_args()
    try:result=run(args)
    except Exception:
        print("OCR model smoke failed; check isolated DB and pinned models",file=sys.stderr);return 1
    print(json.dumps(result,sort_keys=True));return 0


if __name__=="__main__":
    raise SystemExit(main())
