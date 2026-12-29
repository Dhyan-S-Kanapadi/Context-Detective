"""Prepare a reproducible local VitaminC test sample without network access.

Dataset: Schuster, Fisch and Barzilay (NAACL 2021), VitaminC, CC BY-SA 3.0.
https://aclanthology.org/2021.naacl-main.52/
https://huggingface.co/datasets/tals/vitaminc
Only the explicit pinned public test file is accepted by this CLI. The
generated data is a local evaluation input, not evidence for user claims.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from .verification import MAX_EXCERPT
from .verification_eval import validate_dataset

REVISION = "e4daf445c059e87f61f0fbe47a52c1303eb27d89"
TEST_SHA256 = "71663a8c2b55cb48f119e46e26450cbb60027e53996a6aea0901a2270828a0fb"
MAX_TEST_BYTES = 30_000_000
SEED = "context-detective-vitamin-c-v1"
LABELS = {"SUPPORTS": "supports", "REFUTES": "contradicts", "NOT ENOUGH INFO": "unknown"}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalized_digest(text: str) -> str:
    return _digest(" ".join(text.casefold().split()))


def sample_records(records, per_label: int, *, seed: str = SEED, split: str = "test", exclude=()) -> tuple[dict, dict]:
    """Choose balanced real revisions, one case per page, using a fixed hash order.

    Eligibility deliberately matches the worker's text excerpt bound; longer
    evidence, synthetic revisions, blank pages and malformed records are not
    sampled. This is a filtered, balanced diagnostic, not the full benchmark.
    """
    if not 1 <= per_label <= 100:
        raise ValueError("per-label sample count must be between 1 and 100")
    if split not in {"validation", "test"}:
        raise ValueError("invalid sample split")
    excluded_ids = {case.case_id for case in exclude}
    eligible = {label: [] for label in LABELS}
    seen_ids = set()
    excluded = Counter()
    for row in records:
        if not isinstance(row, dict):
            excluded["invalid_record"] += 1
            continue
        if row.get("revision_type") != "real":
            excluded["non_real_revision"] += 1
            continue
        label = row.get("label")
        claim, evidence, page, uid = (row.get(key) for key in ("claim", "evidence", "page", "unique_id"))
        if (label not in LABELS or not all(isinstance(value, str) and value.strip()
                                         for value in (claim, evidence, page, uid))):
            excluded["invalid_record"] += 1
            continue
        if len(evidence) > MAX_EXCERPT or len(claim) > 2000 or len(page) > 128 or len(uid) > 128:
            excluded["over_budget_record"] += 1
            continue
        if uid in seen_ids:
            raise ValueError("duplicate eligible test ID")
        seen_ids.add(uid)
        eligible[label].append((_digest(seed + "\0" + uid), uid, claim, evidence, page))

    for rows in eligible.values():
        rows.sort()
    eligible_counts = {LABELS[label]: len(rows) for label, rows in eligible.items()}
    offsets = {label: 0 for label in LABELS}
    used_pages = {" ".join(value.casefold().split()) for case in exclude
                  for value in (case.group_id, *(p.source_id for p in case.premises))}
    used_text = {_normalized_digest(value) for case in exclude
                 for value in (case.claim, *(p.text for p in case.premises))}
    cases = []
    # Interleave the class queues to avoid systematically giving one class
    # first access to shared pages. No model predictions are used in selection.
    for _ in range(per_label):
        for label in LABELS:
            rows = eligible[label]
            while offsets[label] < len(rows):
                row = rows[offsets[label]]
                offsets[label] += 1
                _, uid, claim, evidence, page = row
                normalized_page = " ".join(page.casefold().split())
                fingerprints = {_normalized_digest(claim), _normalized_digest(evidence)}
                if uid in excluded_ids or normalized_page in used_pages or fingerprints & used_text:
                    continue
                used_pages.add(normalized_page)
                used_text.update(fingerprints)
                cases.append({"case_id": uid, "group_id": page, "split": split,
                              "claim": claim, "premises": [{"source_id": page, "text": evidence}],
                              "expected": LABELS[label]})
                break
            else:
                raise ValueError("not enough eligible independent pages for a balanced sample")
    return {
        "dataset_id": "vitaminc-real-test-balanced",
        "version": REVISION + "-sample-v1",
        "kind": "labeled_text_benchmark",
        "cases": cases,
    }, {"eligible_by_label": eligible_counts, "excluded": dict(excluded),
        "selected_per_label": per_label, "selection_seed": seed}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a bounded balanced VitaminC real-revision test sample.")
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-label", type=int, default=30)
    args = parser.parse_args(argv)
    try:
        with Path(args.test_jsonl).open("rb") as source:
            raw = source.read(MAX_TEST_BYTES + 1)
        if len(raw) > MAX_TEST_BYTES or hashlib.sha256(raw).hexdigest() != TEST_SHA256:
            raise ValueError("not the pinned VitaminC test file")
        rows = (json.loads(line) for line in raw.splitlines() if line.strip())
        dataset, stats = sample_records(rows, args.per_label)
        encoded = json.dumps(dataset, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        validate_dataset(encoded)
        with Path(args.output).open("xb") as output:
            output.write(encoded)
        print(json.dumps(stats, sort_keys=True))
        return 0
    except Exception:
        print("VitaminC sample preparation failed; check the pinned test input, sample size and new output path",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
