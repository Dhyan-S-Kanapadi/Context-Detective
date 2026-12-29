"""Validation-only comparison of a larger pinned CPU NLI candidate.

This module is not a worker configuration option. It deliberately refuses to
score the test split in the original calibration sample. A separate untouched
holdout is needed before any candidate can be considered further.
"""
import argparse
import json
import sys
import time

from .local_nli import LocalNliProvider, MODEL_FILE
from .verification_calibration import (
    POLICY_VERSION, choose_policy, metrics, read_bounded, score_split, write_new,
)
from .verification_eval import MAX_DATASET_BYTES, validate_dataset
from .verification_proposal import VerifierIdentity

MODEL = "cross-encoder/nli-deberta-v3-base"
REVISION = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
MODEL_SHA256 = "36784d97274ef019db9f54fd16812f9a460e787703658b0f3b2200999692680b"
DATASET_SHA256 = "d5d36b492b3e6d704add2bb269b53b88a41dc044bce7d3eca98ea6f9cccb5873"
FILES = {
    "config.json": ("897e756eb59d3183adb505952e7910e7cbc7750a43f3b3747a96b688d2b02a47", 64_000),
    "tokenizer.json": ("5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964", 16_000_000),
    MODEL_FILE: (MODEL_SHA256, 244_422_412),
}


class CandidateNliProvider(LocalNliProvider):
    """Same offline pair scoring, pinned base checkpoint instead of xsmall."""
    identity = VerifierIdentity(MODEL, REVISION, MODEL_SHA256, "local-nli-base-experiment-v1")
    files = FILES


def compare_validation(dataset, provider):
    rows, latency = score_split(dataset, "validation", provider)
    floor = choose_policy(rows)
    return {"dataset_sha256": DATASET_SHA256, "model": MODEL, "model_revision": REVISION,
            "model_sha256": MODEL_SHA256, "policy_version": POLICY_VERSION,
            "split": "validation", "scope": "single_premise_text_only_not_factual_or_visual",
            "strict_margin_floor": floor, "baseline": metrics(rows, floor, baseline=True),
            "selective": metrics(rows, floor), "inference_latency_ms": latency}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dataset", "model-directory", "output"):
        parser.add_argument("--"+flag, required=True)
    args = parser.parse_args(argv)
    try:
        raw = read_bounded(args.dataset, MAX_DATASET_BYTES, DATASET_SHA256)
        dataset = validate_dataset(raw)
        start = time.monotonic()
        candidate = CandidateNliProvider(args.model_directory)
        startup_ms = round((time.monotonic()-start)*1000, 3)
        result = compare_validation(dataset, candidate)
        result["model_initialization_ms"] = startup_ms
        write_new(args.output, result)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception:
        print("Candidate comparison failed; check pinned artifacts and validation dataset", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
