"""Offline-only selective NLI evaluation on pinned, disjoint VitaminC samples.

A logit margin is not a probability. The policy is never used by the worker.
Calibration is restricted to validation examples; the frozen policy is checked
against its validation/dataset/model identity before a separate test run.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from .local_nli import LocalNliProvider, MODEL_SHA256, REVISION as MODEL_REVISION
from .verification_benchmark import REVISION, TEST_SHA256, MAX_TEST_BYTES, sample_records
from .verification_eval import MAX_DATASET_BYTES, validate_dataset
from .verification_proposal import VerificationUnavailable

DEV_SHA256 = "0f2dc4ebe005b6864fe7c0f90450fe064943f5b30ec9ecd653ecbc1bda75c47b"
DIAGNOSTIC_SHA256 = "bb1bed9956f08b66976090d8cd1ebf6e81b3b672202e3a9b2ec16207d7d70fb5"
SEED = "context-detective-vitamin-c-calibration-v1"
POLICY_VERSION = "single-premise-strict-margin-v1"
LABELS = ("supports", "contradicts", "unknown")
MODEL_LABELS = {"entailment": "supports", "contradiction": "contradicts", "neutral": "unknown"}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read_bounded(path, limit, sha=None):
    with Path(path).open("rb") as source:
        raw = source.read(limit + 1)
    if len(raw) > limit or (sha is not None and hashlib.sha256(raw).hexdigest() != sha):
        raise ValueError("invalid data size or pinned digest")
    return raw


def write_new(path, value):
    with Path(path).open("xb") as output:
        output.write(encode(value))


def prepare(dev, test, diagnostic, validation_per_label=100, test_per_label=50):
    old = validate_dataset(read_bounded(diagnostic, MAX_DATASET_BYTES, DIAGNOSTIC_SHA256))
    def rows(path, digest):
        raw = read_bounded(path, MAX_TEST_BYTES, digest)
        return (json.loads(line) for line in raw.splitlines() if line.strip())
    val, val_stats = sample_records(rows(dev, DEV_SHA256), validation_per_label,
                                   seed=SEED+"-validation", split="validation", exclude=old.cases)
    chosen = validate_dataset(encode(val))
    held, held_stats = sample_records(rows(test, TEST_SHA256), test_per_label,
                                     seed=SEED+"-test", split="test", exclude=old.cases+chosen.cases)
    result = {"dataset_id": "vitaminc-real-calibration-disjoint", "version": REVISION+"-calibration-v1",
              "kind": "labeled_text_benchmark", "cases": val["cases"]+held["cases"]}
    validate_dataset(encode(result))
    return result, {"validation": val_stats, "test": held_stats}


def score_split(dataset, split, provider):
    rows = []
    durations = []
    for case in dataset.cases:
        if case.split != split:
            continue
        if len(case.premises) != 1 or case.expected not in LABELS:
            raise ValueError("calibration supports single-premise three-label cases only")
        started = time.monotonic()
        try:
            scored = provider.score(case.premises[0].text, case.claim, started+provider.budget_seconds)
            if scored is None:
                prediction, margin = "unknown", None
            else:
                label, margin = scored
                prediction = MODEL_LABELS[label]
                if not math.isfinite(margin) or margin < 0:
                    raise VerificationUnavailable("invalid margin")
        except (VerificationUnavailable, KeyError, TypeError, ValueError):
            prediction, margin = "failure", None
        durations.append((time.monotonic()-started)*1000)
        rows.append((case.expected, prediction, margin))
    if not rows:
        raise ValueError("empty evaluation split")
    ordered = sorted(durations)
    return rows, {"p50": round(ordered[math.ceil(.5*len(rows))-1], 3),
                  "p95": round(ordered[math.ceil(.95*len(rows))-1], 3)}


def choose_policy(rows):
    # Select the maximal-coverage strict margin rule with zero incorrect
    # non-unknown predictions on validation. None means abstain on all.
    wrong = [margin for gold, pred, margin in rows
             if pred in LABELS[:2] and pred != gold and margin is not None]
    floor = max(wrong, default=-1.0)
    if not any(pred == gold and pred in LABELS[:2] and margin is not None and margin > floor
               for gold, pred, margin in rows):
        return None
    return floor


def metrics(rows, floor, *, baseline=False):
    confusion = {gold: {pred: 0 for pred in (*LABELS, "failure")} for gold in LABELS}
    for gold, pred, margin in rows:
        if not baseline and pred in LABELS[:2] and (floor is None or margin is None or margin <= floor):
            pred = "unknown"
        confusion[gold][pred] += 1
    count = len(rows)
    covered = sum(row["supports"]+row["contradicts"] for row in confusion.values())
    correct_covered = sum(confusion[label][label] for label in LABELS[:2])
    unknown_count = sum(confusion["unknown"].values())
    return {"cases": count, "confusion": confusion, "correct": sum(confusion[x][x] for x in LABELS),
            "accuracy": sum(confusion[x][x] for x in LABELS)/count,
            "non_unknown": covered, "coverage": covered/count,
            "incorrect_non_unknown": covered-correct_covered,
            "conditional_accuracy": correct_covered/covered if covered else None,
            "unknown_overclaims": confusion["unknown"]["supports"]+confusion["unknown"]["contradicts"],
            "unknown_expected": unknown_count,
            "failures": sum(row["failure"] for row in confusion.values())}


def identity(raw):
    return {"dataset_sha256": hashlib.sha256(raw).hexdigest(), "model_sha256": MODEL_SHA256,
            "model_revision": MODEL_REVISION, "policy_version": POLICY_VERSION}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for flag in ("dev", "test", "diagnostic", "output"):
        prep.add_argument("--"+flag, required=True)
    for command in ("calibrate", "test"):
        run = sub.add_parser(command)
        for flag in ("dataset", "model-directory", "output"):
            run.add_argument("--"+flag, required=True)
        if command == "test":
            run.add_argument("--policy", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            dataset, stats = prepare(args.dev, args.test, args.diagnostic)
            write_new(args.output, dataset)
            print(json.dumps(stats, sort_keys=True))
            return 0
        raw = read_bounded(args.dataset, MAX_DATASET_BYTES)
        dataset = validate_dataset(raw)
        ids = identity(raw)
        if args.command == "test":
            policy_raw = read_bounded(args.policy, 20_000)
            policy = json.loads(policy_raw)
            if any(policy.get(k) != v for k, v in ids.items()) or policy.get("split") != "validation":
                raise ValueError("policy provenance mismatch")
            floor = policy["strict_margin_floor"]
            if floor is not None and (type(floor) not in (int, float) or not math.isfinite(floor) or floor < -1):
                raise ValueError("invalid frozen floor")
            split = "test"
        else:
            split = "validation"
        provider = LocalNliProvider(args.model_directory)
        rows, latency = score_split(dataset, split, provider)
        if split == "validation":
            floor = choose_policy(rows)
        result = {**ids, "split": split, "scope": "single_premise_text_only_not_factual_or_visual",
                  "strict_margin_floor": floor, "baseline": metrics(rows, floor, baseline=True),
                  "selective": metrics(rows, floor), "inference_latency_ms": latency}
        if split == "test":
            result["policy_sha256"] = hashlib.sha256(policy_raw).hexdigest()
        write_new(args.output, result)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception:
        print("Calibration failed: check pinned inputs, split, model and new output path", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
