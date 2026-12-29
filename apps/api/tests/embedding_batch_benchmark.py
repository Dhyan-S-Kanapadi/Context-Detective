"""Real same-process CPU CLIP/PostgreSQL cold and warm diagnostic.

Only an exact hash-pinned prior implementation may be loaded. Use a newly
migrated disposable loopback context_smoke_* database with no existing rows.
No production traffic, user content or external inference. Deletes only the
synthetic rows it creates, and retains no benchmark inputs in Git.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid

from PIL import Image
from sqlalchemy import delete,func,select

from app.db import session_factory
from app.embeddings import ClipProvider,embed_source
from app.evidence_storage import EvidenceStore
from app.models import EmbeddingCache,EvidenceEmbedding,EvidenceImage,EvidencePassage,EvidenceSource,Investigation,Job
from app.visual_retrieval_benchmark import verify_clip_cache
from production_process_smoke import require_loopback_disposable

BASELINE_SHA="d0bcf335c7725e653aba7676f590d021a3265c37e77ca98fbfde7bc4c97038ff"


def load_baseline(path):
    p=Path(path)
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BASELINE_SHA:
        raise ValueError("expected exact pinned pre-batch source")
    name="app._embedding_benchmark_baseline"
    spec=importlib.util.spec_from_file_location(name,p)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    # Compile the already verified snapshot, not a second path read.
    exec(compile(raw,str(p),"exec"),module.__dict__)
    return module.embed_source


class CountProvider:
    def __init__(self,provider):
        self.provider=provider;self.identity=provider.identity
        self.text_token_limit=provider.text_token_limit
        self.text_calls=0;self.image_calls=0
    def segment_text(self,text):return self.provider.segment_text(text)
    def embed_texts(self,texts):
        self.text_calls+=1
        return self.provider.embed_texts(texts)
    def embed_images(self,images):
        self.image_calls+=1
        return self.provider.embed_images(images)
    def reset(self):self.text_calls=0;self.image_calls=0


def digest(text):return hashlib.sha256(text.encode()).hexdigest()


def one(factory,provider,implementation,root):
    identity=uuid.uuid4().hex
    store=EvidenceStore(str(root))
    captions=[f"Synthetic scene {i}: the blue sample is on a plain tabletop beside a white block." for i in range(20)]
    # Fixed duplicated text and identical image: cache should remain exact.
    texts=captions[:8]+captions[:2]+captions[8:]
    stream=io.BytesIO()
    Image.new("RGB",(32,32),"blue").save(stream,format="PNG")
    stage,sha,_=store.stage_bytes(stream.getvalue())
    key=store.finalize(stage,sha)
    with factory.begin() as session:
        src=EvidenceSource(source_identity=identity,source_url="https://example.invalid/smoke",
                           title="Synthetic benchmark",content_hash=digest("".join(texts)),
                           visibility="private",owner_scope=identity)
        session.add(src);session.flush();sid=src.id
        session.add_all([EvidencePassage(source_id=sid,position=i,text=text,
                         content_hash=digest(text),chunking_version="synthetic") for i,text in enumerate(texts)])
        session.add(EvidenceImage(source_id=sid,storage_key=key,content_hash=sha,mime_type="image/png",width=32,height=32))
    results=[]
    ids=[]
    try:
        for kind in ("cold","warm"):
            provider.reset();started=time.perf_counter()
            result=implementation(factory,provider,store,identity,"private",identity)
            results.append({"phase":kind,"seconds":round(time.perf_counter()-started,4),
                            "text_model_calls":provider.text_calls,"image_model_calls":provider.image_calls,
                            "created":result["created"],"reused":result["reused"]})
        with factory() as session:
            rows=session.scalars(select(EmbeddingCache)).all()
            ids=[row.id for row in rows]
            vectors={row.cache_key:list(row.vector) for row in rows}
            link_count=session.scalar(select(func.count()).select_from(EvidenceEmbedding))
            assert len(vectors)==21 and link_count==23 and results[1]["created"]==0
        return results,vectors
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id==sid))
            # This database was explicitly confirmed empty and is dedicated
            # to this benchmark. Delete only exact cache keys for this sample.
            keys=[provider.identity.cache_key(digest(text),"text") for text in captions]
            keys.append(provider.identity.cache_key(sha,"image"))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.cache_key.in_(keys)))


def run(args):
    if not __debug__:raise ValueError("benchmark assertions must be enabled")
    url=os.environ["DATABASE_URL"]
    require_loopback_disposable(url,args.confirm_disposable)
    factory=session_factory(url)
    with factory() as session:
        for model in (Investigation,Job,EvidenceSource,EmbeddingCache,EvidenceEmbedding):
            if session.scalar(select(func.count()).select_from(model)):
                raise ValueError("database must be empty")
    baseline=load_baseline(args.baseline)
    verify_clip_cache(args.model_cache)
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    provider=CountProvider(ClipProvider(cache_folder=args.model_cache))
    provider.embed_texts(["synthetic warm-up outside timing"])
    all_results=[]
    with tempfile.TemporaryDirectory(prefix="context-batch-benchmark-") as temp:
        for index,order in enumerate((("baseline","batched"),("batched","baseline"))):
            vectors={}
            for label in order:
                impl=baseline if label=="baseline" else embed_source
                results,vectors[label]=one(factory,provider,impl,Path(temp)/(str(index)+"-"+label))
                all_results.append({"trial":index+1,"implementation":label,"measurements":results})
            assert set(vectors["baseline"])==set(vectors["batched"])
            minimum=min(sum(a*b for a,b in zip(vectors["baseline"][key],vectors["batched"][key],strict=True))/
                        (math.hypot(*vectors["baseline"][key])*math.hypot(*vectors["batched"][key]))
                        for key in vectors["baseline"])
            assert minimum>.99999
            all_results[-1]["minimum_cosine_agreement"]=minimum
    return {"scope":"same-process synthetic source, actual CPU CLIP and PostgreSQL, not load test",
            "model_startup_excluded":True,"baseline_sha256":BASELINE_SHA,"trials":all_results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",required=True)
    parser.add_argument("--model-cache",required=True)
    parser.add_argument("--confirm-disposable",action="store_true")
    args=parser.parse_args()
    try:result=run(args)
    except Exception:
        print("Embedding benchmark failed; verify pinned baseline/model and disposable database",file=sys.stderr)
        return 1
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
