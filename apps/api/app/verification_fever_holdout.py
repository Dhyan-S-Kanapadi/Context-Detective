"""Evaluate the frozen FEVER candidate on a separately pinned fresh sample."""
import argparse
import hashlib
import json
import math
import sys

from .verification_benchmark import MAX_TEST_BYTES, TEST_SHA256, sample_records
from .verification_calibration import (
    DIAGNOSTIC_SHA256, POLICY_VERSION, encode, metrics, read_bounded, score_split,
)
from .verification_candidate import DATASET_SHA256
from .verification_eval import MAX_DATASET_BYTES, validate_dataset
from .verification_fever_candidate import FeverCandidate, MODEL, MODEL_SHA256, REVISION

POLICY_SHA = "702b9716eb71547320dcf1f67caa92dc4431afdb9a52dacede5a75415c60c6ad"
HOLDOUT_SHA = "bc2d259f846d772515a99f7a1c1507fd3a8012beb4bea72aee0b5fe1ad2e350b"
SEED = "context-detective-fever-specialist-holdout-v1"


def prepare(test, diagnostic, previous):
    old = validate_dataset(read_bounded(diagnostic,MAX_DATASET_BYTES,DIAGNOSTIC_SHA256))
    prior = validate_dataset(read_bounded(previous,MAX_DATASET_BYTES,DATASET_SHA256))
    raw = read_bounded(test,MAX_TEST_BYTES,TEST_SHA256)
    chosen, stats = sample_records((json.loads(line) for line in raw.splitlines() if line.strip()),
                                    100, seed=SEED, split="test", exclude=old.cases+prior.cases)
    chosen["dataset_id"] = "vitaminc-fever-specialist-fresh-holdout"
    chosen["version"] = "e4daf445c059e87f61f0fbe47a52c1303eb27d89-fever-holdout-v1"
    result = encode(chosen)
    validate_dataset(result)
    if hashlib.sha256(result).hexdigest()!=HOLDOUT_SHA:
        raise ValueError("fresh holdout digest differs from pinned sample")
    return result, stats


def policy_floor(raw):
    if hashlib.sha256(raw).hexdigest()!=POLICY_SHA:
        raise ValueError("frozen validation policy hash mismatch")
    policy=json.loads(raw)
    expected={"dataset_sha256":DATASET_SHA256,"model":MODEL,"model_revision":REVISION,
              "model_sha256":MODEL_SHA256,"policy_version":POLICY_VERSION,"split":"validation"}
    if any(policy.get(k)!=v for k,v in expected.items()):
        raise ValueError("invalid frozen policy provenance")
    floor=policy["strict_margin_floor"]
    if (type(floor) not in (int,float) or not math.isfinite(floor) or floor < -1
            or policy["selective"]["incorrect_non_unknown"]!=0
            or policy["selective"]["non_unknown"]==0):
        raise ValueError("invalid frozen policy")
    return floor


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    prep=sub.add_parser("prepare")
    for field in ("test","diagnostic","previous","output"):
        prep.add_argument("--"+field,required=True)
    evalp=sub.add_parser("evaluate")
    for field in ("dataset","policy","model-directory","output"):
        evalp.add_argument("--"+field,required=True)
    args=parser.parse_args(argv)
    try:
        if args.mode=="prepare":
            raw,stats=prepare(args.test,args.diagnostic,args.previous)
            with open(args.output,"xb") as f:
                f.write(raw)
            print(json.dumps(stats,sort_keys=True))
            return 0
        raw=read_bounded(args.dataset,MAX_DATASET_BYTES,HOLDOUT_SHA)
        dataset=validate_dataset(raw)
        if len(dataset.cases)!=300 or any(case.split!="test" for case in dataset.cases):
            raise ValueError("invalid pinned holdout")
        floor=policy_floor(read_bounded(args.policy,20_000,POLICY_SHA))
        provider=FeverCandidate(args.model_directory)
        rows,latency=score_split(dataset,"test",provider)
        result={"dataset_sha256":HOLDOUT_SHA,"policy_sha256":POLICY_SHA,
                "model":MODEL,"model_revision":REVISION,"model_sha256":MODEL_SHA256,
                "policy_version":POLICY_VERSION,"split":"test",
                "scope":"single_premise_text_only_not_factual_or_visual",
                "strict_margin_floor":floor,"baseline":metrics(rows,floor,baseline=True),
                "selective":metrics(rows,floor),"inference_latency_ms":latency}
        with open(args.output,"xb") as f:
            f.write(encode(result))
        print(json.dumps(result,sort_keys=True))
        return 0
    except Exception:
        print("Fresh FEVER holdout failed; check pinned sample, policy, artifacts and output path",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
