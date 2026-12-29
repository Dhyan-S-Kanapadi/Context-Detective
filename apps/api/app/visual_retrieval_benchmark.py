"""Offline diagnostic: recover a supplied image's archive reference, not truth.

Only the explicit licensed NASA archive manifest is supported. The caller must
supply an isolated empty PostgreSQL database. Evidence/vector rows are created
and queried in a single transaction and always rolled back; no production data
or private upload is used. Image bytes are verified before model inference.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

from PIL import Image
from sqlalchemy import select, func

from .db import session_factory
from .embeddings import ClipProvider, cache_or_link, validate_vector
from .models import EvidenceSource, EvidencePassage, EvidenceImage, EmbeddingCache
from .retrieval import retrieve_evidence, retrieve_image_origins

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MISSIONS = (11,12,15,17)
CATEGORIES = ("lander","flag","equipment")
DATASET_ID = "nasa-apollo-retrieval-v1"
MANIFEST_SHA256 = "cd15727559ee8859981f70302cd8d5cdd12dbae0faceca7d2490b965f68f4882"
CLIP_SNAPSHOT = "models--sentence-transformers--clip-ViT-B-32/snapshots/afe976e3f4ea04b633edb0089a7e5088ddbe9212"
CLIP_FILES = {
    "0_CLIPModel/config.json": (4025, "f77ab2f54a03090c5dcac397670c254c39cd7a311611cafb5a79de3b07cd13ff"),
    "0_CLIPModel/merges.txt": (524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    "0_CLIPModel/preprocessor_config.json": (316, "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd"),
    "0_CLIPModel/pytorch_model.bin": (605266175, "a62934cf6216e42859223aed2df08b4f1bd0042cb31be80d2db5cd54f71c0d16"),
    "0_CLIPModel/special_tokens_map.json": (389, "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf"),
    "0_CLIPModel/tokenizer_config.json": (1015, "c1b654c8f65282c4a3a9f6ab42ea41e940de0fe12e06a38fdd86534e889fa88e"),
    "0_CLIPModel/vocab.json": (961143, "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69"),
    "config_sentence_transformers.json": (116, "7ce74d59a1f531a538d4daf3df7058d4a6ab724768da0929a38deabe90fabd3b"),
    "modules.json": (122, "c05ee467d00d460b77a264597d9af76121e3e87300ae0777f3c8fdb9babaaa79"),
}
NAMESPACE = uuid.UUID("99787d90-c7d3-4d79-be44-2a0f4bf35245")


def load_manifest(path):
    return _load_pinned_manifest(path, MANIFEST_SHA256, DATASET_ID, MISSIONS, 12, set(CATEGORIES))


def _load_pinned_manifest(path, expected_digest, dataset_id, missions, count, categories):
    with Path(path).open("rb") as source:
        raw = source.read(50_001)
    if len(raw) > 50_000 or hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("manifest size or pinned digest mismatch")
    data = json.loads(raw)
    if data.get("dataset_id") != dataset_id or data.get("source_policy") != "https://www.nasa.gov/nasa-brand-center/images-and-media/":
        raise ValueError("unexpected archive dataset")
    rows = data.get("images")
    if not isinstance(rows,list) or len(rows) != count:
        raise ValueError("unexpected sample size")
    pairs, ids, hashes = set(), set(), set()
    fields = {"nasa_id","mission","category","caption","archive_url","image_url","archive_date","credit","filename","sha256","bytes"}
    for row in rows:
        if not isinstance(row,dict) or set(row)!=fields:
            raise ValueError("invalid manifest row")
        nasa_id = row["nasa_id"]
        if not isinstance(nasa_id,str) or not re.fullmatch(r"[Aa][Ss]\d{2}-\d{2,3}-\d{4,5}",nasa_id):
            raise ValueError("invalid NASA identifier")
        if type(row["mission"]) is not int or row["mission"] not in missions or int(nasa_id[2:4]) != row["mission"]:
            raise ValueError("inconsistent mission")
        if (row["category"] not in categories or row["credit"] != "NASA / Johnson Space Center"
                or row["filename"] != nasa_id+".jpg"
                or row["archive_url"] != "https://images.nasa.gov/details/"+nasa_id
                or row["image_url"] != f"https://images-assets.nasa.gov/image/{nasa_id}/{nasa_id}~small.jpg"
                or not isinstance(row["archive_date"],str) or not re.fullmatch(r"19[67]\d-\d\d-\d\dT00:00:00Z",row["archive_date"])
                or not isinstance(row["caption"],str) or not 1 <= len(row["caption"]) <= 200
                or not isinstance(row["sha256"],str) or not re.fullmatch(r"[0-9a-f]{64}",row["sha256"])
                or type(row["bytes"]) is not int or not 1 <= row["bytes"] <= MAX_IMAGE_BYTES):
            raise ValueError("invalid archive metadata")
        pair=(row["mission"],row["category"])
        if pair in pairs or nasa_id.casefold() in ids or row["sha256"] in hashes:
            raise ValueError("duplicate sample, source or bytes")
        pairs.add(pair); ids.add(nasa_id.casefold()); hashes.add(row["sha256"])
    return rows, hashlib.sha256(raw).hexdigest()


def verify_clip_cache(cache):
    root=Path(cache).resolve(strict=True)
    for name,(size,expected) in CLIP_FILES.items():
        path=(root/CLIP_SNAPSHOT/name).resolve(strict=True)
        if root not in path.parents or not path.is_file() or path.stat().st_size!=size:
            raise ValueError("invalid CLIP cache artifact")
        digest=hashlib.sha256()
        remaining=size
        with path.open("rb") as source:
            while remaining:
                data=source.read(min(1024*1024,remaining))
                if not data:
                    raise ValueError("truncated CLIP cache artifact")
                digest.update(data)
                remaining-=len(data)
            if source.read(1) or digest.hexdigest()!=expected:
                raise ValueError("CLIP cache digest mismatch")


def load_original(root,row):
    root=Path(root).resolve(strict=True)
    path=root/row["filename"]
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
        raise ValueError("invalid local image path")
    with path.open("rb") as source:
        raw=source.read(MAX_IMAGE_BYTES+1)
    if len(raw)!=row["bytes"] or hashlib.sha256(raw).hexdigest()!=row["sha256"]:
        raise ValueError("archive preview bytes do not match manifest")
    with Image.open(io.BytesIO(raw)) as image:
        if image.format!="JPEG" or image.width*image.height>40_000_000:
            raise ValueError("invalid archive image")
        image.load()
        return image.convert("RGB")


def transformed_query(image):
    """Center 80% crop, resize to max 320px, JPEG quality 80; no archive IDs."""
    w,h=image.size
    crop=image.crop((w//10,h//10,w-w//10,h-h//10))
    try:
        crop.thumbnail((320,320), Image.Resampling.LANCZOS)
        buf=io.BytesIO()
        crop.save(buf,format="JPEG",quality=80)
        with Image.open(buf) as decoded:
            decoded.load()
            return decoded.convert("RGB")
    finally:
        crop.close()


def source_id(row):
    return uuid.uuid5(NAMESPACE,row["nasa_id"].casefold())


def make_cases(rows):
    indexed={(row["mission"],row["category"]):row for row in rows}
    cases=[]
    for row in rows:
        next_mission=MISSIONS[(MISSIONS.index(row["mission"])+1)%len(MISSIONS)]
        # A different mission caption is a generated diagnostic input, not a
        # claim that the original photographer or archive made the error.
        cases.append((row,"aligned",row["caption"]))
        cases.append((row,"mismatched",indexed[next_mission,row["category"]]["caption"]))
    return cases


def embed_text(provider,text):
    segments=provider.segment_text(text)
    vectors=provider.embed_texts(segments)
    if not vectors or len(vectors)!=len(segments):
        raise ValueError("invalid query text embeddings")
    return validate_vector([sum(row[i] for row in vectors) for i in range(provider.identity.dimension)],
                           provider.identity.dimension)


def seed(session,rows,images,provider):
    if session.scalar(select(func.count()).select_from(EvidenceSource)) or session.scalar(select(func.count()).select_from(EmbeddingCache)):
        raise ValueError("benchmark database must contain no existing evidence or embedding cache")
    for row,image in zip(rows,images):
        sid=source_id(row)
        caption=row["caption"]
        content_hash=hashlib.sha256(caption.encode()).hexdigest()
        passage_id=uuid.uuid5(sid,"passage")
        image_id=uuid.uuid5(sid,"image")
        source=EvidenceSource(id=sid,visibility="public",source_url=row["archive_url"],title=caption,
                              source_identity=row["nasa_id"],content_hash=content_hash,
                              provenance={"origin":"nasa_archive_benchmark","image_url":row["image_url"],
                                          "archive_date":row["archive_date"],"credit":row["credit"]})
        session.add(source);session.flush()
        session.add_all([EvidencePassage(id=passage_id,source_id=sid,position=0,text=caption,
                                        content_hash=content_hash,chunking_version="benchmark-v1"),
                         EvidenceImage(id=image_id,source_id=sid,storage_key="original/"+row["sha256"][:2]+"/"+image_id.hex,
                                       content_hash=row["sha256"],mime_type="image/jpeg",width=image.width,height=image.height,caption=caption)])
        session.flush()
        segments=provider.segment_text(caption)
        values=provider.embed_texts(segments)
        if len(values)!=len(segments) or not values:
            raise ValueError("invalid evidence text embeddings")
        for index,(segment,vector) in enumerate(zip(segments,values)):
            cache_or_link(session,provider,hashlib.sha256(segment.encode()).hexdigest(),"text",
                          vector,passage_id=passage_id,segment_index=index)
        vectors=provider.embed_images([image])
        if len(vectors)!=1:
            raise ValueError("invalid evidence image embeddings")
        cache_or_link(session,provider,row["sha256"],"image",vectors[0],image_id=image_id)


def compare(session,rows,images,provider):
    per_group=defaultdict(list)
    image_vectors={}
    for row,original in zip(rows,images):
        with transformed_query(original) as image:
            values=provider.embed_images([image])
        if len(values)!=1:
            raise ValueError("invalid transformed image vector")
        image_vectors[row["nasa_id"]]=values[0]
    texts={}
    for row,group,query in make_cases(rows):
        if query not in texts:
            texts[query]=embed_text(provider,query)
        for mode in ("text","multimodal","image_origin"):
            for k in (1,3,5):
                if mode=="image_origin":
                    results=retrieve_image_origins(session,owner_scope=None,identity=provider.identity,
                        query_image_vector=image_vectors[row["nasa_id"]],limit=k)
                else:
                    results=retrieve_evidence(session,owner_scope=None,identity=provider.identity,
                            query_vector=texts[query],query_text=query,limit=k,
                            query_image_vector=image_vectors[row["nasa_id"]] if mode=="multimodal" else None)
                ranked=list(dict.fromkeys(hit.source_id for hit in results))[:k]
                target=source_id(row)
                rr=1/(ranked.index(target)+1) if target in ranked else 0.0
                per_group[(group,mode,k)].append(rr)
    return [{"group":g,"mode":m,"k":k,"cases":len(values),
             "hits":sum(v>0 for v in values),"recall":sum(v>0 for v in values)/len(values),
             "mrr":sum(values)/len(values)} for (g,m,k),values in sorted(per_group.items())]


def main(argv=None, *, provider=None, factory=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--image-root",required=True)
    parser.add_argument("--model-cache",required=True)
    parser.add_argument("--confirm-disposable",action="store_true")
    args=parser.parse_args(argv)
    images=[]
    try:
        if not args.confirm_disposable or not os.getenv("DATABASE_URL"):
            raise ValueError("explicit disposable database and DATABASE_URL required")
        rows,digest=load_manifest(args.manifest)
        for row in rows:
            images.append(load_original(args.image_root,row))
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
        if provider is None:
            verify_clip_cache(args.model_cache)
        started=time.monotonic()
        provider=provider or ClipProvider(cache_folder=args.model_cache)
        startup=time.monotonic()-started
        factory=factory or session_factory(os.environ["DATABASE_URL"])
        with factory() as session:
            try:
                seed(session,rows,images,provider)
                metrics=compare(session,rows,images,provider)
            finally:
                session.rollback()
        print(json.dumps({"dataset":DATASET_ID,"manifest_sha256":digest,"model":provider.identity.model,
                         "revision":provider.identity.revision,"clip_artifact_sha256":CLIP_FILES["0_CLIPModel/pytorch_model.bin"][1],"model_initialization_seconds":round(startup,3),
                         "corpus_images":len(rows),"scope":"archive_origin_retrieval_not_factual_or_visual_verdict",
                         "query_transform":"center_80_percent_max320_jpeg80","metrics":metrics},sort_keys=True))
        return 0
    except Exception:
        print("Visual retrieval benchmark failed; verify pinned manifest/model, image bytes and disposable DB",file=sys.stderr)
        return 1
    finally:
        for image in images:
            image.close()


if __name__=="__main__":
    raise SystemExit(main())
