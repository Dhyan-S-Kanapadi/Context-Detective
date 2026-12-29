"""Offline open-set archive-origin diagnostic; never authorizes a verdict."""
import argparse
from collections import Counter
from dataclasses import dataclass, asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from .db import session_factory
from .embeddings import ClipProvider
from .retrieval import retrieve_image_origins
from .visual_retrieval_benchmark import (
    CLIP_FILES, MANIFEST_SHA256, _load_pinned_manifest, load_manifest,
    load_original, seed, source_id, transformed_query, verify_clip_cache,
)

HOLDOUT_ID = "nasa-apollo-origin-holdout-v1"
HOLDOUT_SHA = "b8f67011569f39d8f6a533fc09bc52c8a95c800e12f92fcbb2835f81daf3fc90"
HOLDOUT_CATEGORIES = {
    "lander", "flag", "astronaut_boulder", "soil", "seismometer", "reflector",
    "crater", "rover", "rock", "boulder", "magnetometer",
}
PROTOCOL = "top2-source-dedup-strict-cosine-v1"
TRANSFORM = "center_80_percent_max320_jpeg80"


def load_holdout(path, dev_path):
    rows, digest = _load_pinned_manifest(path, HOLDOUT_SHA, HOLDOUT_ID,
                                         (14, 16), 12, HOLDOUT_CATEGORIES)
    dev, _ = load_manifest(dev_path)
    if (Counter(row["mission"] for row in rows) != {14: 6, 16: 6}
            or {r["nasa_id"].casefold() for r in rows} & {r["nasa_id"].casefold() for r in dev}
            or {r["sha256"] for r in rows} & {r["sha256"] for r in dev}):
        raise ValueError("invalid independent mission groups or overlapping images")
    return rows, digest


@dataclass(frozen=True)
class Observation:
    correct: bool
    score: float
    absent_score: float


def observe(target, hits):
    """Removing the true source leaves the best other source in the top two."""
    if len(hits) != 2 or hits[0].source_id == hits[1].source_id:
        raise ValueError("expected two unique source ranks")
    scores = [hit.cosine_similarity for hit in hits]
    if not all(math.isfinite(s) and -1 <= s <= 1 for s in scores) or scores[0] < scores[1]:
        raise ValueError("invalid cosine scores/order")
    correct = hits[0].source_id == target
    return Observation(correct, scores[0], scores[1] if correct else scores[0])


def collect(session, rows, images, provider):
    observations = []
    for row, image in zip(rows, images, strict=True):
        with transformed_query(image) as query:
            vectors = provider.embed_images([query])
        if len(vectors) != 1:
            raise ValueError("invalid image query vector count")
        # The expected archive ID is used only AFTER retrieval.
        hits = retrieve_image_origins(session, owner_scope=None, identity=provider.identity,
                                      query_image_vector=vectors[0], limit=2)
        observations.append(observe(source_id(row), hits))
    return observations


def metrics(observations, floor):
    if not observations or not math.isfinite(floor) or not -1 <= floor <= 1:
        raise ValueError("invalid observations or floor")
    admitted = [obs for obs in observations if obs.score > floor]
    correct = sum(obs.correct for obs in admitted)
    n = len(observations)
    return {
        "queried_images": n, "rank1_correct": sum(obs.correct for obs in observations),
        "positive_admitted": len(admitted), "positive_correct": correct,
        "positive_wrong": len(admitted)-correct, "positive_coverage": len(admitted)/n,
        "conditional_accuracy": correct/len(admitted) if admitted else None,
        "absent_false_matches": sum(obs.absent_score > floor for obs in observations),
        "absent_queries": n,
    }


def calibrate(observations):
    if not observations:
        raise ValueError("no development observations")
    floor = max([obs.absent_score for obs in observations] +
                [obs.score for obs in observations if not obs.correct])
    return floor, metrics(observations, floor)


def binding(provider):
    return {
        "protocol": PROTOCOL, "query_transform": TRANSFORM,
        "development_manifest_sha256": MANIFEST_SHA256,
        "clip_artifact_sha256": CLIP_FILES["0_CLIPModel/pytorch_model.bin"][1],
        "embedding_identity": asdict(provider.identity),
    }


def load_policy(path, expected_sha, provider):
    with Path(path).open("rb") as f:
        data = f.read(8193)
    if len(data) > 8192 or hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError("frozen policy digest mismatch")
    result = json.loads(data)
    expected = binding(provider)
    if (set(result) != set(expected) | {"strict_floor", "development_metrics"}
            or any(result[k] != v for k,v in expected.items())
            or type(result["strict_floor"]) not in (int,float)
            or not math.isfinite(result["strict_floor"])
            or not -1 <= result["strict_floor"] <= 1):
        raise ValueError("invalid frozen development policy")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "evaluate"))
    parser.add_argument("--development-manifest", required=True)
    parser.add_argument("--holdout-manifest")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--model-cache", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--policy-sha256")
    parser.add_argument("--confirm-disposable", action="store_true")
    args=parser.parse_args(argv)
    images=[]
    try:
        if not args.confirm_disposable or not os.getenv("DATABASE_URL"):
            raise ValueError("explicit disposable database and DATABASE_URL required")
        if args.mode == "calibrate":
            if args.holdout_manifest or args.policy_sha256:
                raise ValueError("calibrate only on development")
            rows, digest=load_manifest(args.development_manifest)
        else:
            if not args.holdout_manifest or not args.policy_sha256:
                raise ValueError("holdout requires frozen policy digest")
            rows,digest=load_holdout(args.holdout_manifest,args.development_manifest)
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
        verify_clip_cache(args.model_cache)
        provider=ClipProvider(cache_folder=args.model_cache)
        policy=load_policy(args.policy,args.policy_sha256,provider) if args.mode=="evaluate" else None
        for row in rows:
            images.append(load_original(args.image_root,row))
        with session_factory(os.environ["DATABASE_URL"])() as session:
            try:
                seed(session,rows,images,provider)
                obs=collect(session,rows,images,provider)
            finally:
                session.rollback()
        if args.mode=="calibrate":
            floor, result=calibrate(obs)
            policy={**binding(provider),"strict_floor":floor,"development_metrics":result}
            raw=(json.dumps(policy,sort_keys=True,indent=2)+"\n").encode()
            # Never overwrite an already frozen policy.
            with Path(args.policy).open("xb") as f:
                f.write(raw)
            policy_sha=hashlib.sha256(raw).hexdigest()
        else:
            floor=policy["strict_floor"]
            result=metrics(obs,floor)
            policy_sha=args.policy_sha256
        print(json.dumps({"mode":args.mode,"manifest_sha256":digest,
                         "policy_sha256":policy_sha,"strict_floor":floor,
                         "scope":"archive_origin_only_not_authentication_or_truth",
                         "metrics":result},sort_keys=True))
        return 0
    except Exception:
        print("Open-set benchmark failed; verify pinned assets, frozen policy and disposable database",file=sys.stderr)
        return 1
    finally:
        for image in images:
            image.close()


if __name__=="__main__":
    raise SystemExit(main())
