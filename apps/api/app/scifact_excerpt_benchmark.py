"""Evaluation-only fixed, query-aware excerpts on frozen BM25 records.

Candidates are maximal contiguous, whitespace-token-bounded windows of at
most 600 characters. Maximize distinct casefolded Unicode word overlap
weighted by corpus passage document frequency (IDF); ties earliest start.
No annotation, label, model output or query split enters selection.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import sys
import time

from sqlalchemy import func, select
from .db import session_factory
from .models import EvidenceSource, EvidencePassage
from .scifact_retrieval_benchmark import (
    ARCHIVE_SHA256, OWNER, load_archive, prepare, check_disposable, seed,
    prepare_lexical_cache, cached_search, strict_search,
)
from .scifact_bm25_benchmark import make_index, query_terms, gold_rationales, normalize, score_ranking
from .verification import MAX_EXCERPT

POLICY = "idf-contiguous-window-v1"


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    excerpt: str


def words(value):
    return set(re.findall(r"\w+", value.casefold()))


def passage_idf(passages):
    freq = Counter()
    for passage in passages.values():
        freq.update(words(passage))
    n = len(passages)
    return {term: math.log1p((n - df + .5) / (df + .5)) for term, df in freq.items()}


def choose_window(passage, query, idf, limit=MAX_EXCERPT):
    if not 1 <= limit <= MAX_EXCERPT or not passage.strip():
        raise ValueError("invalid excerpt bounds")
    if len(passage) <= limit:
        return Window(0, len(passage), passage)
    matches = list(re.finditer(r"\S+", passage))
    query_words = words(query)
    token_words = [words(m.group()) & query_words for m in matches]
    best = None
    right = 0
    counts = Counter()
    for left, match in enumerate(matches):
        if right < left:
            right = left
        while right < len(matches) and matches[right].end() - match.start() <= limit:
            counts.update(token_words[right])
            right += 1
        if right > left:
            score = math.fsum(idf.get(term, 0.0) for term in sorted(counts))
            start, end = match.start(), matches[right - 1].end()
            if best is None or score > best[0]:
                best = (score, start, end)
            counts.subtract(token_words[left])
            counts = +counts
        else:
            # This single whitespace token is longer than the bound; skip.
            right = left + 1
    if best is None:
        # Refuse to silently manufacture a complete-token window.
        raise ValueError("no complete token fits excerpt bound")
    _, start, end = best
    return Window(start, end, passage[start:end])


def verified_passages(session):
    rows = session.execute(
        select(EvidencePassage.source_id, EvidencePassage.id, EvidencePassage.text, EvidencePassage.content_hash)
        .join(EvidenceSource, EvidenceSource.id == EvidencePassage.source_id)
        .where(EvidenceSource.visibility == "private", EvidenceSource.owner_scope == OWNER))
    passages = {}
    for sid, pid, passage, digest in rows:
        if hashlib.sha256(passage.encode()).hexdigest() != digest:
            raise ValueError("stored passage hash mismatch")
        passages[(sid, pid)] = passage
    return passages


def evaluate(session, cases, index, passages, idf, rationales):
    prefix, selected = Counter(), Counter()
    changes = Counter()
    durations = []
    for pos, (cid, query, _) in enumerate(cases):
        strict = cached_search(session, query, return_records=True)
        if pos < 3 and [r[0] for r in strict] != strict_search(session, query):
            raise ValueError("strict source parity failed")
        ranked = strict or index.search(query_terms(session, query))
        fixed = {key: normalize(passages[key][:MAX_EXCERPT]) for key in ranked}
        started = time.monotonic()
        windows = {key: choose_window(passages[key], query, idf) for key in ranked}
        durations.append((time.monotonic() - started) * 1000)
        for key, w in windows.items():
            if not (0 <= w.start < w.end <= len(passages[key]) and
                    w.end - w.start <= MAX_EXCERPT and w.excerpt == passages[key][w.start:w.end]):
                raise ValueError("invalid source substring")
            changes["records"] += 1
            changes["nonzero_offset"] += w.start > 0
        a = score_ranking(ranked, rationales[cid], fixed)
        b = score_ranking(ranked, rationales[cid], {key: normalize(w.excerpt) for key, w in windows.items()})
        prefix.update(a)
        selected.update(b)
        for k in ("top3_supplied_rationale", "top10_rationale"):
            changes[k + "_gains"] += b[k] and not a[k]
            changes[k + "_losses"] += a[k] and not b[k]
    counts = ("top10_gold", "top3_supplied_gold", "top3_supplied_rationale", "top10_rationale")
    return {"cases": len(cases), "prefix": {k: prefix[k] for k in counts},
            "window": {k: selected[k] for k in counts}, **dict(changes),
            "window_p50_ms": round(sorted(durations)[math.ceil(.5 * len(cases))-1], 3),
            "window_p95_ms": round(sorted(durations)[math.ceil(.95 * len(cases))-1], 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--confirm-disposable", action="store_true")
    args = parser.parse_args(argv)
    try:
        url = os.environ.get("DATABASE_URL", "")
        check_disposable(url, args.confirm_disposable)
        corpus, train = load_archive(args.archive, "train")
        other_corpus, dev = load_archive(args.archive, "dev")
        if corpus != other_corpus:
            raise ValueError("corpus mismatch")
        documents, train_cases = prepare(corpus, train, "train")
        _, dev_cases = prepare(corpus, dev, "dev")
        rationales = gold_rationales(corpus, train + dev)
        factory = session_factory(url)
        with factory() as session:
            try:
                n = seed(session, documents)
                prepare_lexical_cache(session)
                index = make_index(session)
                passages = verified_passages(session)
                if index.n != n or set(index.length) != set(passages):
                    raise ValueError("passage accounting mismatch")
                started = time.monotonic()
                idf = passage_idf(passages)
                idf_seconds = time.monotonic() - started
                train_result = evaluate(session, train_cases, index, passages, idf, rationales)
                dev_result = evaluate(session, dev_cases, index, passages, idf, rationales)
                # Compare previously recorded source and rationale counts; never
                # use these baselines to select windows.
                expected = [(90, 86, 30, 41), (170, 156, 56, 79)]
                for result, baseline in zip((train_result, dev_result), expected):
                    if tuple(result["prefix"].values()) != baseline:
                        raise ValueError("frozen BM25 baseline changed")
            finally:
                session.rollback()
        with factory() as session:
            if session.scalar(select(func.count()).select_from(EvidenceSource)):
                raise ValueError("benchmark did not roll back")
        print(json.dumps({"archive_sha256": ARCHIVE_SHA256, "policy": POLICY,
                          "documents": len(documents), "passages": n, "idf_terms": len(idf),
                          "idf_seconds": round(idf_seconds, 3), "train": train_result, "dev": dev_result,
                          "scope": "exact annotation text containment, no verifier or factual verdict"}, sort_keys=True))
        return 0
    except Exception:
        print("SciFact excerpt benchmark failed; verify isolated DB and pinned archive", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
