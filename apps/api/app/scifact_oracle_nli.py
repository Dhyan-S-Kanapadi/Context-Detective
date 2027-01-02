"""Evaluate the existing text proposal gate on supplied SciFact evidence.

This is an oracle-evidence diagnostic of the pinned model, not open retrieval,
a public claim verdict, or image accuracy. The separate insufficient cohort
measures proposals on cited abstracts without annotated rationales.
No thresholds are tuned on the official labeled development split.
"""
import argparse
from collections import Counter
import hashlib
import json
import re
import sys
import time

from .scifact_retrieval_benchmark import ARCHIVE_SHA256, load_archive
from .verification_eval import MAX_PREMISES, MAX_EXCERPT, evaluate_dataset, validate_dataset
from .local_nli import LocalNliProvider, proposal_from_classifier
from .verification_fever_candidate import FeverCandidate, MODEL, REVISION, MODEL_SHA256
from .verification_proposal import VerifierIdentity, VerificationInput


class FeverOracleProvider(FeverCandidate):
    """Evaluation adapter only; never registered in the worker runtime.

    Reuse exactly the existing proposal aggregation and grounding semantics.
    The model's argmax string is already mapped by its pinned label order;
    no confidence threshold, selection or calibration uses the dev labels.
    """
    identity = VerifierIdentity(MODEL, REVISION, MODEL_SHA256, "fever-oracle-eval-v1")

    def propose(self, request: VerificationInput) -> str:
        deadline = time.monotonic() + self.budget_seconds

        def classify(premise, claim):
            scored = self.score(premise, claim, deadline)
            return scored[0] if scored is not None else None

        return proposal_from_classifier(request, classify)


def oracle_cases(corpus, claims):
    docs = {row["doc_id"]: row["abstract"] for row in corpus}
    entries, skipped = [], Counter()
    for row in claims:
        gold = row["evidence"]
        if not gold:
            skipped["no_annotated_rationale"] += 1
            continue
        premises, labels = [], set()
        if len(gold) > MAX_PREMISES:
            skipped["too_many_documents"] += 1
            continue
        for key, rationales in sorted(gold.items(), key=lambda x: int(x[0])):
            abstracts = docs[int(key)]
            doc_labels = {r["label"] for r in rationales}
            if len(doc_labels) != 1 or not doc_labels <= {"SUPPORT", "CONTRADICT"}:
                raise ValueError("invalid gold labels")
            labels.update(doc_labels)
            selected = None
            for rationale in rationales:
                indices = rationale["sentences"]
                if not indices or any(type(i) is not int or not 0 <= i < len(abstracts) for i in indices):
                    raise ValueError("invalid rationale sentence reference")
                text = " ".join(abstracts[i] for i in sorted(set(indices)))
                if text.strip() and len(text) <= MAX_EXCERPT and selected is None:
                    # First complete rationale that fits; do not truncate or use predictions.
                    selected = text
            if selected is None:
                skipped["rationale_over_excerpt_budget"] += 1
                break
            premises.append({"source_id": key, "text": selected})
        else:
            if len({" ".join(p["text"].casefold().split()) for p in premises}) != len(premises):
                skipped["duplicate_premises"] += 1
                continue
            expected = "conflicting" if len(labels) == 2 else {"SUPPORT": "supports", "CONTRADICT": "contradicts"}[next(iter(labels))]
            entries.append({"case_id": str(row["id"]), "group_id": str(row["id"]), "split": "validation",
                            "claim": row["claim"], "premises": premises, "expected": expected})
    dataset = {"dataset_id": "scifact-gold-rationale-oracle-dev", "version": "official-archive-11c62128-v1",
               "kind": "labeled_text_benchmark", "cases": entries}
    return validate_dataset(json.dumps(dataset, ensure_ascii=False).encode()), dict(skipped)


def insufficient_cases(corpus, claims):
    """Published no-rationale claims, restricted to their cited abstracts.

    Choose one complete <=MAX_EXCERPT sentence per cited document by maximal
    unique word overlap with the claim, then earliest sentence order.
    No predictions, labels beyond cohort membership, or external retrieval.
    """
    docs = {row["doc_id"]: row["abstract"] for row in corpus}
    entries, skipped = [], Counter()

    def words(text):
        return set(re.findall(r"\w+", text.casefold()))

    for row in claims:
        if row["evidence"]:
            skipped["has_annotated_rationale"] += 1
            continue
        cited = row["cited_doc_ids"]
        if not cited:
            skipped["no_cited_document"] += 1
            continue
        if any(type(doc_id) is not int or doc_id not in docs for doc_id in cited):
            raise ValueError("cited document missing from corpus")
        if len(set(cited)) > MAX_PREMISES:
            skipped["too_many_documents"] += 1
            continue
        claim_words = words(row["claim"])
        premises, seen = [], set()
        for doc_id in sorted(set(cited)):
            candidates = [text for text in docs[doc_id] if text.strip() and len(text) <= MAX_EXCERPT]
            if not candidates:
                skipped["no_fitting_sentence"] += 1
                break
            # max preserves the first sentence on equal overlap.
            selected = max(candidates, key=lambda text: len(words(text) & claim_words))
            normalized = " ".join(selected.casefold().split())
            if normalized not in seen:
                seen.add(normalized)
                premises.append({"source_id": str(doc_id), "text": selected})
        else:
            entries.append({"case_id": str(row["id"]), "group_id": str(row["id"]), "split": "validation",
                            "claim": row["claim"], "premises": premises, "expected": "unknown"})
    dataset = {"dataset_id": "scifact-cited-insufficient-dev", "version": "official-archive-11c62128-v1",
               "kind": "labeled_text_benchmark", "cases": entries}
    return validate_dataset(json.dumps(dataset, ensure_ascii=False).encode()), dict(skipped)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--cohort", choices=("gold", "insufficient"), default="gold",
                        help="gold rationales or cited abstracts without annotated evidence")
    parser.add_argument("--provider", choices=("xsmall", "fever"), default="xsmall",
                        help="offline diagnostic only; never changes runtime settings")
    args = parser.parse_args(argv)
    try:
        select_cases = oracle_cases if args.cohort == "gold" else insufficient_cases
        dataset, skipped = select_cases(*load_archive(args.archive, "dev"))
        provider_type = LocalNliProvider if args.provider == "xsmall" else FeverOracleProvider
        model = provider_type(args.model_directory)
        result = evaluate_dataset(dataset, "validation", model)
        canonical = json.dumps(dataset.model_dump(mode="json"), ensure_ascii=False, sort_keys=True,
                               separators=(",", ":")).encode()
        result.update(archive_sha256=ARCHIVE_SHA256, dataset_sha256=hashlib.sha256(canonical).hexdigest(),
                      excluded=skipped,
                      scope=("annotated supplied gold rationale only, no unknown-class evaluation or factual/image verdict"
                             if args.cohort == "gold" else
                             "cited abstracts with no annotated rationale; expected unknown relative to supplied text, not claim truth"))
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception:
        print("SciFact oracle diagnostic failed; check pinned archive and model", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
