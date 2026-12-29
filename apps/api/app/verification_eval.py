"""Offline text-proposal evaluation, not real-world image factual accuracy."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .verification import MAX_EXCERPT, ResolvedCitation
from .verification_proposal import VerificationInput, provider_identity, run_proposal

MAX_DATASET_BYTES = 1_000_000
MAX_CASES = 1000
MAX_PREMISES = 20
LABELS = ("supports", "contradicts", "unknown", "conflicting")
FAILURES = ("rejected", "provider_unavailable", "invalid_assessment")
Label = Literal["supports", "contradicts", "unknown", "conflicting"]
Split = Literal["train", "validation", "test"]


class Premise(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    source_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=MAX_EXCERPT)


class Case(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    case_id: str = Field(min_length=1, max_length=128)
    group_id: str = Field(min_length=1, max_length=128)
    split: Split
    claim: str = Field(min_length=1, max_length=2000)
    premises: list[Premise] = Field(min_length=1, max_length=MAX_PREMISES)
    expected: Label


class Dataset(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    dataset_id: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=64)
    kind: Literal["synthetic_fixture", "labeled_text_benchmark"]
    cases: list[Case] = Field(min_length=1, max_length=MAX_CASES)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _fingerprint(text: str) -> str:
    return hashlib.sha256(" ".join(text.casefold().split()).encode("utf-8")).hexdigest()


def validate_dataset(raw: bytes) -> Dataset:
    if not isinstance(raw, bytes) or len(raw) > MAX_DATASET_BYTES:
        raise ValueError("evaluation dataset exceeds byte limit")
    try:
        dataset = Dataset.model_validate(json.loads(raw, object_pairs_hook=_unique_object))
    except (ValueError, ValidationError, RecursionError) as exc:
        raise ValueError("invalid evaluation dataset schema") from exc

    seen_case_ids = set()
    # Detect exact normalized-text, group and source overlap across splits.
    # This does not detect paraphrases, undisclosed grouping or model training leakage.
    split_by_key = {}
    for case in dataset.cases:
        if case.case_id in seen_case_ids:
            raise ValueError("duplicate evaluation case ID")
        seen_case_ids.add(case.case_id)
        if not case.claim.strip() or not case.group_id.strip() or not case.case_id.strip():
            raise ValueError("blank evaluation case fields")
        keys = [("group", case.group_id), ("text", _fingerprint(case.claim))]
        seen_premises = set()
        for premise in case.premises:
            if not premise.text.strip() or not premise.source_id.strip():
                raise ValueError("blank evaluation premise fields")
            fingerprint = _fingerprint(premise.text)
            if fingerprint in seen_premises:
                raise ValueError("duplicate premise within evaluation case")
            seen_premises.add(fingerprint)
            keys.extend([("source", premise.source_id), ("text", fingerprint)])
        for key in keys:
            prior = split_by_key.setdefault(key, case.split)
            if prior != case.split:
                raise ValueError("evaluation split leakage: group, source or exact normalized text overlaps")
    return dataset


def _provider_input(case: Case) -> VerificationInput:
    # No expected label, case ID, group ID, split or dataset ID is passed to
    # inference. The evidence is provided text, not a verified database record.
    citations = []
    for index, premise in enumerate(case.premises):
        digest = hashlib.sha256(premise.text.encode("utf-8")).hexdigest()
        citations.append(ResolvedCitation(
            evidence_id=f"evaluation-{index}", source_id=f"evaluation-source-{index}",
            kind="passage", record_hash=digest, source_hash=digest,
            title="Labeled evaluation premise", source_url="https://example.invalid/evaluation",
            published_at=None, event_at=None, excerpt=premise.text, image_integrity="not_applicable",
        ))
    return VerificationInput(claim=case.claim, upload_sha256="0" * 64, evidence=tuple(citations))


def evaluate_dataset(dataset: Dataset, split: Split, provider) -> dict:
    selected = [case for case in dataset.cases if case.split == split]
    if not selected:
        raise ValueError("requested evaluation split has no cases")
    predictions = (*LABELS, *FAILURES)
    confusion = {expected: {label: 0 for label in predictions} for expected in LABELS}
    durations = []
    for case in selected:
        started = time.monotonic()
        assessment = run_proposal(provider, _provider_input(case))
        durations.append((time.monotonic() - started) * 1000)
        status = assessment.get("status")
        if status in FAILURES:
            prediction = status
        else:
            check = next((check for check in assessment.get("checks", [])
                          if check.get("aspect") == "claim"), {})
            prediction = check.get("status")
            if prediction not in LABELS:
                prediction = "invalid_assessment"
        # Never use a provider result as a decisive public verdict.
        if assessment.get("public_verdict") != "insufficient_evidence":
            prediction = "invalid_assessment"
        confusion[case.expected][prediction] += 1

    total = len(selected)
    non_unknown = ("supports", "contradicts", "conflicting")
    correct = sum(confusion[label][label] for label in LABELS)
    covered = sum(confusion[label][pred] for label in LABELS for pred in non_unknown)
    correct_covered = sum(confusion[label][label] for label in non_unknown)
    unknown_expected = sum(confusion["unknown"].values())
    unknown_overclaims = sum(confusion["unknown"][pred] for pred in non_unknown)
    failures = sum(confusion[label][pred] for label in LABELS for pred in FAILURES)
    ordered = sorted(durations)

    def percentile(q):
        return round(ordered[max(0, math.ceil(q * total) - 1)], 3)

    return {
        "dataset_id": dataset.dataset_id, "dataset_version": dataset.version,
        "dataset_kind": dataset.kind, "split": split, "cases": total,
        "scope": "text_claim_proposal_not_factual_or_visual_accuracy",
        "provider": provider_identity(provider),
        "confusion": confusion, "correct": correct, "accuracy": correct / total,
        "non_unknown_proposals": covered, "proposal_coverage": covered / total,
        "accuracy_on_non_unknown_proposals": correct_covered / covered if covered else None,
        "unknown_expected_cases": unknown_expected,
        "non_unknown_on_unknown_expected": unknown_overclaims,
        "non_unknown_rate_on_unknown_expected": unknown_overclaims / unknown_expected if unknown_expected else None,
        "failed_assessments": failures,
        "latency_ms": {"p50": percentile(.5), "p95": percentile(.95)},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate offline text-claim proposals on explicit labeled local cases.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True, choices=("train", "validation", "test"))
    parser.add_argument("--model-directory", required=True)
    args = parser.parse_args(argv)
    try:
        with Path(args.dataset).open("rb") as source:
            raw = source.read(MAX_DATASET_BYTES + 1)
        dataset = validate_dataset(raw)
        if not any(case.split == args.split for case in dataset.cases):
            raise ValueError("requested evaluation split has no cases")
        from .local_nli import LocalNliProvider
        initialized = time.monotonic()
        provider = LocalNliProvider(args.model_directory)
        startup_ms = (time.monotonic() - initialized) * 1000
        result = evaluate_dataset(dataset, args.split, provider)
        result["dataset_sha256"] = hashlib.sha256(raw).hexdigest()
        result["model_initialization_ms"] = round(startup_ms, 3)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception:
        print("verification evaluation failed; check the labeled dataset and pinned local model", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
