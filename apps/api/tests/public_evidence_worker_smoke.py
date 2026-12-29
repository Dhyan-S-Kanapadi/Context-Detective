"""Real local CLIP/NLI, original archive bytes and captured article revision.

Offline by default; explicit live mode sends only a fixed public Apollo
query to Wikimedia. Exact pinned archive input, separate disposable DB and
new evidence/upload roots. Keeps all data
for inspection; caller discards DB and storage together. Not quality metrics.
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
from PIL import Image
from sqlalchemy import func, select

from app.db import session_factory
from app.embeddings import ClipProvider, embed_source
from app.evidence_repository import SourceInput, create_source_with_records, commit_with_finalized_files
from app.evidence_storage import EvidenceStore
from app.local_nli import LocalNliProvider
from app.main import Settings, create_app
from app.models import EvidenceSource, EmbeddingCache, EvidenceArtifact, Investigation, Job, UploadedAsset
from app.safe_fetch import FetchedSource
from app.visual_retrieval_benchmark import load_manifest, load_original, verify_clip_cache
from app.web_ingestion import ingest_web_source
from app.wikimedia_discovery import REVISION_PREFIX, PERMALINK_PREFIX
from app.worker import DefaultRunner, claim_job, finish_job
from production_process_smoke import require_loopback_disposable

WIKI_REV=1370208767
WIKI_SIZE=105807
WIKI_SHA="dd01a8efd7fd4a8efe2d90bde686d6c2bb6c1832bb0b96365f270bd62ca9bb3f"
CLAIM="Apollo 11's lunar module Eagle landed on the Moon."
OWNER="local-development-user"


def checked_inputs(args):
    rows,_=load_manifest(args.manifest)
    row=next(r for r in rows if r["nasa_id"]=="as11-40-5927")
    with load_original(args.image_root,row) as image:
        dimensions=image.size
    with (Path(args.image_root)/row["filename"]).open("rb") as f:
        photo=f.read(row["bytes"]+1)
    if len(photo)!=row["bytes"] or hashlib.sha256(photo).hexdigest()!=row["sha256"]:
        raise ValueError("NASA preview bytes changed")
    article=None
    if not args.live_wikimedia:
        with Path(args.wiki_html).open("rb") as f:
            article=f.read(WIKI_SIZE+1)
        if len(article)!=WIKI_SIZE or hashlib.sha256(article).hexdigest()!=WIKI_SHA:
            raise ValueError("captured Wikipedia revision bytes changed")
    return row,dimensions,photo,article


def run(args):
    if not __debug__:
        raise ValueError("smoke assertions must be enabled")
    database_url=os.environ["DATABASE_URL"]
    require_loopback_disposable(database_url,args.confirm_disposable)
    factory=session_factory(database_url)
    with factory() as session:
        for model in (Investigation,Job,UploadedAsset,EvidenceSource,EmbeddingCache):
            if session.scalar(select(func.count()).select_from(model)):
                raise ValueError("smoke database must be empty")
    nasa,dimensions,photo,article=checked_inputs(args)
    verify_clip_cache(args.model_cache)
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    provider=ClipProvider(cache_folder=args.model_cache)
    nli=LocalNliProvider(args.nli_model)
    root=Path(args.work_dir).resolve();root.mkdir(parents=True,exist_ok=False)
    store=EvidenceStore(str(root/"evidence"))
    # Public government archive metadata text is a paraphrase from the pinned
    # manifest, not an independent claim label. Preserve the exact JPEG bytes.
    staged,digest,_=store.stage_bytes(photo)
    key=store.finalize(staged,digest)
    caption=nasa["caption"];text_hash=hashlib.sha256(caption.encode()).hexdigest()
    identity="nasa-demo-"+nasa["nasa_id"]
    item=SourceInput(nasa["archive_url"],"NASA / JSC Apollo 11 archive photo",
                     text_hash,"public",None,identity,
                     license_metadata={"credit":nasa["credit"],
                       "policy":"https://www.nasa.gov/nasa-brand-center/images-and-media/"},
                     provenance={"origin":"nasa_archive_demo","image_url":nasa["image_url"],
                                 "archive_date":nasa["archive_date"],"image_sha256":digest})
    with factory() as session:
        source,_=commit_with_finalized_files(session,store,[key],lambda:create_source_with_records(
            session,item,[(0,caption,text_hash,"archive-caption-demo-v1")],
            [(key,digest,"image/jpeg",*dimensions,caption)]))
        nasa_id=source.id
    claim="Lunar Module Eagle" if args.live_wikimedia else CLAIM
    wiki_id=None
    wiki_url=REVISION_PREFIX+str(WIKI_REV)+"/html"
    img=embed_source(factory,provider,store,identity,"public",None)
    wiki={"created":0}
    discovery=None
    if args.live_wikimedia:
        from app.run_worker import build_text_discovery
        from app.wikimedia_discovery import WikimediaSearch
        discovery=build_text_discovery(factory,store,WikimediaSearch(timeout=15),
                                       provider_name="wikimedia",limit=1)
    else:
        fetched=FetchedSource(wiki_url,"text/html",article)
        wiki_id,_=ingest_web_source(factory,store,fetched,title="Lunar Module Eagle",
                                    visibility="private",owner_scope=OWNER,discovery_provider="wikimedia")
        wiki_identity=hashlib.sha256(wiki_url.encode()).hexdigest()
        wiki=embed_source(factory,provider,store,wiki_identity,"private",OWNER)
    api=create_app(Settings("test","127.0.0.1",8000,database_url,True,str(root/"uploads")))
    with TestClient(api) as client:
        response=client.post("/api/v1/investigations",data={"claim":claim},
                             headers={"Idempotency-Key":"public-evidence-smoke"},
                             files={"image":("archive.jpg",photo,"image/jpeg")})
        assert response.status_code==202
        iid=uuid.UUID(response.json()["investigation_id"])
        if args.live_wikimedia:
            from app.text_search_authorization import authorize_text_search, claim_digest
            assert authorize_text_search(factory,iid,OWNER,"wikimedia",claim_digest(claim))=="created"
        with factory() as session:
            claimed=claim_job(session,lease_seconds=180)
        assert claimed and claimed[0]==iid
        runner=DefaultRunner(factory,provider,str(root/"uploads"),discovery=discovery,evidence_store=store,
                             use_image_query=True,context_report=True,verification_provider=nli)
        report,error=runner.run(iid,claimed[1])
        assert error is None
        with factory() as session:
            assert finish_job(session,iid,claimed[1],report,error)
        final=client.get("/api/v1/investigations/"+str(iid))
        assert final.status_code==200 and final.json()["status"]=="completed"
        report=final.json()["report"]
        assert report["verdict"]=="insufficient_evidence"
        urls={e["source_url"] for e in report["evidence"]}
        assert nasa["archive_url"] in urls
        if not args.live_wikimedia:
            assert PERMALINK_PREFIX+str(WIKI_REV) in urls
        assert any("CC BY-SA 4.0" in limit for limit in report["limitations"])
        with factory() as session:
            artifacts={a.kind:a.payload for a in session.scalars(select(EvidenceArtifact).where(
                EvidenceArtifact.investigation_id==iid)).all()}
            assert any(o["source_id"]==str(nasa_id) and o["status"]=="same_bytes"
                       for o in artifacts["image_provenance"]["observations"])
            assert "verification_proposal" in artifacts and "image_origin_candidates" in artifacts
            if args.live_wikimedia:
                assert artifacts["web_discovery"]["accepted"]==1
                row=session.scalars(select(EvidenceSource).where(EvidenceSource.owner_scope==OWNER)).one()
                wiki_id=row.id
                assert row.source_url in urls and row.provenance["discovery_provider"]=="wikimedia"
                article=store.read(row.provenance["article_storage_key"])
                assert hashlib.sha256(article).hexdigest()==row.provenance["article_sha256"]
            else:
                row=session.get(EvidenceSource,wiki_id)
                assert store.read(row.provenance["article_storage_key"])==article
            assert row.owner_scope==OWNER and row.visibility=="private"
            assert row.license_metadata["license"]=="CC-BY-SA-4.0"
            wiki_revision=row.provenance["wikimedia_revision_id"]
            actual_cache_count=session.scalar(select(func.count()).select_from(EmbeddingCache))
        return {"status":"completed","verdict":report["verdict"],"citation_count":len(report["evidence"]),
                "NASA_archive_cited":True,"Wikipedia_revision_cited":True,
                "article_original_bytes_verified":True,"image_original_same_bytes":True,
                "real_clip_cache_rows":actual_cache_count,
                "real_nli_proposal_persisted":True,"network_calls":args.live_wikimedia,
                "wikimedia_revision":wiki_revision,
                "scope":"live public-source integration smoke, not factual or visual accuracy" if args.live_wikimedia else "offline integration smoke, not factual or visual accuracy"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","image-root","model-cache","nli-model","work-dir"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--wiki-html")
    parser.add_argument("--live-wikimedia",action="store_true",help="Send only the built-in public Apollo query")
    parser.add_argument("--confirm-public-demo-query",action="store_true")
    parser.add_argument("--confirm-disposable",action="store_true")
    args=parser.parse_args()
    if args.live_wikimedia:
        if not args.confirm_public_demo_query or args.wiki_html:
            parser.error("live mode requires explicit public query confirmation and no captured article")
    elif not args.wiki_html or args.confirm_public_demo_query:
        parser.error("offline mode requires pinned captured article and no live confirmation")
    try:
        result=run(args)
    except Exception:
        print("Public evidence smoke failed; verify exact pinned artifacts and disposable DB.",file=sys.stderr)
        return 1
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
