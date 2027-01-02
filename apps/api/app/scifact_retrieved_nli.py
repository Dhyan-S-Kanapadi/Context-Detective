"""Benchmark-only paired lexical retrieval and text-proposal diagnostic.

No external provider, runtime promotion, or factual/visual verdict. A gold
source hit is not a gold rationale hit. Unannotated cases have no labeled truth.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
import sys
import time

from sqlalchemy import func, select
from .db import session_factory
from .models import EvidenceSource, EvidencePassage
from .scifact_retrieval_benchmark import (
    ARCHIVE_SHA256, OWNER, IDENTITY, VECTOR, LIMIT, load_archive, prepare,
    check_disposable, seed, prepare_lexical_cache, cached_search, source_id, relaxed_search,
)
from .scifact_bm25_benchmark import make_index, query_terms, POLICIES
from .scifact_excerpt_benchmark import choose_window, passage_idf, verified_passages
from .retrieval import retrieve_evidence
from .verification import MAX_EXCERPT, ResolvedCitation
from .verification_proposal import VerificationInput, run_proposal, provider_identity
from .scifact_oracle_nli import FeverOracleProvider
from .local_nli import LocalNliProvider

SEED = "scifact-ranked-passage-v1"
SOURCE_LIMIT = 3
COUNT_ANNOTATED = 40
COUNT_UNANNOTATED = 20
BASELINE_POLICIES = POLICIES[:2]
BM25_BASELINE_SHA256 = "e45fdc6c3eb1ee6fef30cc9dc0223dac689714e5106aab9c14064f25c62b90d5"
WINDOW_POLICY = "zero-hit-bm25-query-window"
BASELINE_SHA256 = "76993f2cfcb899ce51bcd71f10093f6b1ca1d8fdc795c2a4700b8ea22589bc62"
DECISIVE = {"supports", "contradicts", "conflicting"}


def select_sample(claims):
    def rank(row):
        return hashlib.sha256(f"{SEED}:{row['id']}".encode()).hexdigest()
    annotated = sorted((r for r in claims if r["evidence"]), key=rank)
    unannotated = sorted((r for r in claims if not r["evidence"]), key=rank)
    if len(annotated) < COUNT_ANNOTATED or len(unannotated) < COUNT_UNANNOTATED:
        raise ValueError("insufficient benchmark cohorts")
    return annotated[:COUNT_ANNOTATED] + unannotated[:COUNT_UNANNOTATED]


def expected_label(row):
    labels = {r["label"] for rationales in row["evidence"].values() for r in rationales}
    if not labels:
        return "unannotated"
    if not labels <= {"SUPPORT", "CONTRADICT"}:
        raise ValueError("invalid annotation")
    return "conflicting" if len(labels) == 2 else {"SUPPORT": "supports", "CONTRADICT": "contradicts"}[next(iter(labels))]


def choose_records(ranked):
    """Three distinct sources from the same top-ten ranked passage records."""
    if len(ranked) > LIMIT:
        raise ValueError("ranking exceeds bound")
    seen, selected = set(), []
    for sid, pid in ranked:
        if sid not in seen:
            seen.add(sid)
            selected.append((sid, pid))
            if len(selected) == SOURCE_LIMIT:
                break
    return selected


def resolve_records(session, ranked, *, query=None, idf=None):
    evidence = []
    for sid, pid in choose_records(ranked):
        record, source = session.execute(
            select(EvidencePassage, EvidenceSource)
            .join(EvidenceSource, EvidencePassage.source_id == EvidenceSource.id)
            .where(EvidencePassage.id == pid, EvidenceSource.id == sid,
                   EvidenceSource.owner_scope == OWNER, EvidenceSource.visibility == "private")
        ).one()
        if hashlib.sha256(record.text.encode()).hexdigest() != record.content_hash:
            raise ValueError("stored passage hash mismatch")
        excerpt = (record.text[:MAX_EXCERPT] if idf is None else
                   choose_window(record.text, query, idf).excerpt)
        if not excerpt.strip():
            raise ValueError("blank excerpt")
        evidence.append(ResolvedCitation(str(pid), str(sid), "passage", record.content_hash,
                                         source.content_hash, source.title, source.source_url,
                                         None, None, excerpt, "not_applicable"))
    return tuple(evidence)


def build_cases(session, sample, bm25_index, *, idf=None):
    for index, row in enumerate(sample):
        query = row["claim"]
        strict = cached_search(session, query, return_records=True)
        # Verify exact passage IDs as well as source order on fixed first 3.
        if index < 3:
            actual = retrieve_evidence(session, owner_scope=OWNER, identity=IDENTITY,
                                       query_vector=VECTOR, query_text=query, limit=LIMIT)
            if strict != [(h.source_id, h.passage_id) for h in actual]:
                raise ValueError("strict cached record ranking differs")
            if [sid for sid, _ in cached_search(session, query, relax=True, return_records=True)] != relaxed_search(session, query):
                raise ValueError("relaxed source parity differs")
        fallback = strict or cached_search(session, query, relax=True, return_records=True)
        bm25 = strict or bm25_index.search(query_terms(session, query))
        gold = {str(source_id(int(k))) for k in row["evidence"]}
        ranked_policies = list(zip(POLICIES, (strict, fallback, bm25)))
        if idf is not None:
            ranked_policies.append((WINDOW_POLICY, bm25))
        for policy, ranked in ranked_policies:
            evidence = resolve_records(session, ranked, query=query,
                                       idf=idf if policy == WINDOW_POLICY else None)
            yield {
                "case_id": row["id"], "policy": policy, "expected": expected_label(row),
                "gold_source_hit": bool(gold & {e.source_id for e in evidence}),
                "gold_top10_hit": bool(gold & {str(sid) for sid, _ in ranked}),
                "request": VerificationInput(query, "0" * 64, evidence),
            }


def canonical_digest(cases):
    # Snapshot exactly the provider inputs and labels, without model scores.
    records = [{"case_id": c["case_id"], "policy": c["policy"], "expected": c["expected"],
                "gold_source_hit": c["gold_source_hit"], "gold_top10_hit": c["gold_top10_hit"],
                "claim": c["request"].claim, "evidence": [
                    {"evidence_id": row.evidence_id, "source_id": row.source_id,
                     "source_hash": row.source_hash, "record_hash": row.record_hash,
                     "excerpt": row.excerpt} for row in c["request"].evidence
                ]} for c in cases]
    return hashlib.sha256(json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_baseline(cases):
    baseline = canonical_digest([c for c in cases if c["policy"] in BASELINE_POLICIES])
    if baseline != BASELINE_SHA256:
        raise ValueError("paired baseline input drift")
    return baseline


def verify_bm25_baseline(cases):
    baseline = canonical_digest([c for c in cases if c["policy"] in POLICIES])
    if baseline != BM25_BASELINE_SHA256:
        raise ValueError("BM25 baseline input drift")
    return baseline


def assess_prediction(provider, request):
    assessment = run_proposal(provider, request)
    if assessment.get("public_verdict") != "insufficient_evidence":
        return "invalid_assessment"
    status = assessment.get("status")
    if status in {"rejected", "provider_unavailable"}:
        return status
    if not request.evidence:
        return "unknown" if assessment.get("reason") == "no_citable_context" else "invalid_assessment"
    claim = next((check for check in assessment.get("checks", ()) if check.get("aspect") == "claim"), {})
    prediction = claim.get("status")
    return prediction if prediction in DECISIVE | {"unknown"} else "invalid_assessment"


def assess_cases(cases, provider):
    # Score identical strict/fallback requests only once per paired claim.
    previous = {}
    groups, runtimes = {}, []
    for c in cases:
        key = (c["case_id"], tuple((e.evidence_id, e.record_hash, e.excerpt) for e in c["request"].evidence))
        if key not in previous:
            started = time.monotonic()
            previous[key] = assess_prediction(provider, c["request"])
            if c["request"].evidence:
                runtimes.append((time.monotonic() - started) * 1000)
        prediction = previous[key]
        group = ("unannotated" if c["expected"] == "unannotated" else
                 "annotated_gold_source_hit" if c["gold_source_hit"] else "annotated_no_gold_source_hit")
        row = groups.setdefault((c["policy"], group), Counter())
        row["cases"] += 1
        row["nonempty"] += bool(c["request"].evidence)
        row["top10_gold_hit"] += c["gold_top10_hit"]
        row["pred_" + prediction] += 1
        if c["expected"] != "unannotated" and prediction in DECISIVE:
            row["matches_annotation" if prediction == c["expected"] else "differs_from_annotation"] += 1
    ordered = sorted(runtimes)
    return {"provider": provider_identity(provider), "unique_assessments": len(previous),
            "model_calls": len(runtimes),
            "nonempty_p50_ms": round(ordered[math.ceil(.5 * len(ordered))-1], 3) if ordered else None,
            "nonempty_p95_ms": round(ordered[math.ceil(.95 * len(ordered))-1], 3) if ordered else None,
            "groups": [{"policy": p, "cohort": g, **dict(v)} for (p, g), v in groups.items()]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--xsmall-directory", required=True)
    parser.add_argument("--fever-directory", required=True)
    parser.add_argument("--confirm-disposable", action="store_true")
    parser.add_argument("--query-aware-window", action="store_true")
    args = parser.parse_args(argv)
    try:
        url = os.environ.get("DATABASE_URL", "")
        check_disposable(url, args.confirm_disposable)
        corpus, claims = load_archive(args.archive, "dev")
        documents, _ = prepare(corpus, claims, "dev")
        sample = select_sample(claims)
        factory = session_factory(url)
        with factory() as session:
            try:
                passages = seed(session, documents)
                prepare_lexical_cache(session)
                index = make_index(session)
                if index.n != passages:
                    raise ValueError("passage accounting mismatch")
                idf = None
                if args.query_aware_window:
                    passages_by_id = verified_passages(session)
                    if set(passages_by_id) != set(index.length):
                        raise ValueError("passage accounting mismatch")
                    idf = passage_idf(passages_by_id)
                cases = list(build_cases(session, sample, index, idf=idf))
                baseline_hash = verify_baseline(cases)
                bm25_hash = verify_bm25_baseline(cases)
                case_hash = canonical_digest(cases)
            finally:
                session.rollback()
        with factory() as session:
            if session.scalar(select(func.count()).select_from(EvidenceSource)):
                raise ValueError("benchmark did not roll back")
        # Separate model initialization after the database transaction is done.
        results = []
        for cls, model_dir in ((LocalNliProvider, args.xsmall_directory), (FeverOracleProvider, args.fever_directory)):
            provider = cls(model_dir)
            results.append(assess_cases(cases, provider))
            del provider
        print(json.dumps({"archive_sha256": ARCHIVE_SHA256, "case_sha256": case_hash,
                          "baseline_case_sha256": baseline_hash,
                          "bm25_baseline_case_sha256": bm25_hash,
                          "claims": len(sample), "policies": POLICIES + ((WINDOW_POLICY,) if args.query_aware_window else ()), "corpus_documents": len(documents),
                          "passages": passages, "results": results,
                          "scope": "lexical-only ranked passage diagnostic, no hidden-test or factual truth claim"}, sort_keys=True))
        return 0
    except Exception:
        print("SciFact ranked-passage diagnostic failed; verify local database and pinned assets", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
