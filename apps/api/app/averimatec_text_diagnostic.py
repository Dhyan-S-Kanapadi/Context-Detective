"""Noncommercial research-only diagnostic of text proposals on annotated multimodal claims.

This is NOT the AVerImaTeC shared-task score, visual inference, retrieval,
or verification of source bytes. Only the organizer's annotated QA text is
supplied. No images, URLs, fact-check justifications or gold labels are sent
to the model. Nothing here is registered with the production worker.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

from .verification_eval import MAX_EXCERPT, MAX_PREMISES, evaluate_dataset, validate_dataset
from .local_nli import LocalNliProvider
from .scifact_oracle_nli import FeverOracleProvider

REVISION = "7e77fb26a1ba86159ff5ba27b59f373b450d6fd0"
MANIFEST_SHA256 = "e9c61d6538acc8e8312cf3137ddf8e06efe2a8a2a5ab60583c56344ae8e81166"
MANIFEST_BYTES = 399313
EXPECTED = {"Supported": "supports", "Refuted": "contradicts", "Not Enough Evidence": "unknown",
            "Conflicting Evidence/Cherrypicking": "conflicting"}


def load_manifest(path):
    with Path(path).open("rb") as source:
        raw = source.read(MANIFEST_BYTES + 1)
    if len(raw) != MANIFEST_BYTES or hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("development manifest does not match pinned revision")
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != 152:
        raise ValueError("unexpected development manifest")
    return rows


def _premise(question, answer):
    kind = answer["answer_type"]
    if kind not in {"Extractive", "Abstractive", "Boolean"}:
        return None, "nontext_or_unanswerable"
    value = answer.get("answer_text")
    url = answer.get("source_url")
    if not isinstance(value, str) or not value.strip() or not isinstance(url, str):
        return None, "missing_text_or_source"
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None, "missing_text_or_source"
    text = f"Question: {question}\nAnswer: {value}"
    if kind == "Boolean":
        explanation = answer.get("boolean_explanation")
        if not isinstance(explanation, str) or not explanation.strip():
            return None, "missing_boolean_explanation"
        text += f"\nExplanation: {explanation}"
    if len(text) > MAX_EXCERPT:
        return None, "over_excerpt_budget"
    return {"source_id": hashlib.sha256(url.encode()).hexdigest(), "text": text}, None


def select_cases(rows):
    cohorts = {"all_annotated_answers_fit_text": [], "partial_annotated_text": []}
    omitted = Counter()
    exclusions = Counter()
    labels = Counter()
    for i, row in enumerate(rows):
        expected = EXPECTED[row["label"]]
        labels[expected] += 1
        claim = row["claim_text"]
        if not isinstance(claim, str) or not claim.strip() or len(claim) > 2000:
            exclusions["invalid_claim"] += 1
            continue
        premises = []
        complete = True
        seen = set()
        for question in row["questions"]:
            q = question["question"]
            if not isinstance(q, str) or not q.strip() or not question["answers"]:
                raise ValueError("invalid question")
            for answer in question["answers"]:
                premise, reason = _premise(q, answer)
                if reason:
                    complete = False
                    omitted[reason] += 1
                    continue
                normalized = " ".join(premise["text"].casefold().split())
                if normalized not in seen:
                    seen.add(normalized)
                    premises.append(premise)
                else:
                    omitted["duplicate_text"] += 1
        if not premises:
            exclusions["no_fitting_annotated_text"] += 1
            continue
        if len(premises) > MAX_PREMISES:
            exclusions["too_many_premises"] += 1
            continue
        cohort = "all_annotated_answers_fit_text" if complete else "partial_annotated_text"
        cohorts[cohort].append({"case_id": str(i), "group_id": str(i), "split": "validation",
                                "claim": claim, "premises": premises, "expected": expected})
    datasets = {name: validate_dataset(json.dumps({"dataset_id": f"averimatec-dev-{name}",
        "version": f"pinned-{REVISION[:8]}-qa-v1", "kind": "labeled_text_benchmark", "cases": cases},
        ensure_ascii=False).encode()) for name, cases in cohorts.items() if cases}
    return datasets, {"official_multimodal_label_counts": dict(labels), "omitted_answers": dict(omitted),
                      "excluded_cases": dict(exclusions)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--provider", choices=("xsmall", "fever"), default="xsmall")
    args = parser.parse_args(argv)
    try:
        datasets, metadata = select_cases(load_manifest(args.manifest))
        model = (LocalNliProvider if args.provider == "xsmall" else FeverOracleProvider)(args.model_directory)
        results = {name: evaluate_dataset(dataset, "validation", model) for name, dataset in datasets.items()}
        digests = {name: hashlib.sha256(json.dumps(dataset.model_dump(mode="json"), ensure_ascii=False,
                    sort_keys=True, separators=(",", ":")).encode()).hexdigest() for name,dataset in datasets.items()}
        print(json.dumps({"scope": "noncommercial annotated-QA text-only comparison with multimodal gold labels; not official benchmark score or truth/visual accuracy",
                          "manifest_sha256": MANIFEST_SHA256, "cohort_sha256": digests,
                          **metadata, "cohorts": results}, sort_keys=True))
        return 0
    except Exception:
        print("AVerImaTeC diagnostic failed; check pinned manifest and model", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
