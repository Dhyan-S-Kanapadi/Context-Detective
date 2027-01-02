"""Evaluation-only BM25 ranker over PostgreSQL-normalized SciFact passages.

No runtime change, embeddings, paid APIs or model inference. Compare fixed
k1=1.2, b=.75 against the existing zero-hit OR policy, including whether the
actual returned excerpt contains all sentences of an annotated rationale.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
import sys
import time

from sqlalchemy import func, select, text
from .db import session_factory
from .models import EvidenceSource, EvidencePassage
from .scifact_retrieval_benchmark import (
    ARCHIVE_SHA256, LIMIT, OWNER, load_archive, prepare, check_disposable,
    seed, prepare_lexical_cache, cached_search, strict_search, relaxed_search, source_id,
)
from .verification import MAX_EXCERPT

K1 = 1.2
B = .75
POLICIES = ("strict", "zero-hit-or-fallback", "zero-hit-bm25-fallback")


class BM25Index:
    def __init__(self, rows):
        self.length = {}
        self.postings = defaultdict(dict)
        for sid, pid, lexeme, frequency in rows:
            key = (sid, pid)
            self.length.setdefault(key, 0)
            if lexeme is None:
                continue
            if not isinstance(lexeme, str) or not lexeme or type(frequency) is not int or frequency <= 0:
                raise ValueError("invalid normalized term frequency")
            if key in self.postings[lexeme]:
                raise ValueError("duplicate lexeme for passage")
            self.postings[lexeme][key] = frequency
            self.length[key] += frequency
        self.n = len(self.length)
        self.avg = sum(self.length.values()) / self.n if self.n else 0
        if not self.avg:
            raise ValueError("empty lexical index")
        self.idf = {term: math.log1p((self.n - len(rows) + .5) / (len(rows) + .5))
                    for term, rows in self.postings.items()}

    def search(self, terms, limit=LIMIT):
        # Same plain-English normalized terms; unique term weighting only.
        terms = sorted(set(terms))
        if len(terms) < 2:
            return []
        scores = defaultdict(float)
        for term in terms:
            for key, tf in self.postings.get(term, {}).items():
                norm = K1 * (1 - B + B * self.length[key] / self.avg)
                scores[key] += self.idf[term] * tf * (K1 + 1) / (tf + norm)
        return sorted(scores, key=lambda key: (-scores[key], str(key[1])))[:limit]


def make_index(session):
    # Frequency derives from the actual positions after PostgreSQL English
    # stemming/stop-word removal; no gold labels or external data used.
    rows = session.execute(text("""
        SELECT source_id, passage_id, term.lexeme, cardinality(term.positions)
        FROM scifact_lexical_cache
        LEFT JOIN LATERAL unnest(document) AS term(lexeme, positions, weights) ON true
    """)).yield_per(5000)
    return BM25Index(rows)


def query_terms(session, query):
    return session.execute(text("SELECT tsvector_to_array(to_tsvector('english', :query))"),
                           {"query": query}).scalar_one()


def normalize(value):
    return " ".join(value.casefold().split())


def gold_rationales(corpus, claims):
    docs = {r["doc_id"]: r["abstract"] for r in corpus}
    result = {}
    for row in claims:
        rationale = {}
        for key, alternatives in row["evidence"].items():
            sentences = docs[int(key)]
            options = []
            for item in alternatives:
                idx = item["sentences"]
                if not idx or any(type(i) is not int or not 0 <= i < len(sentences) for i in idx):
                    raise ValueError("invalid rationale sentence")
                options.append(tuple(normalize(sentences[i]) for i in sorted(set(idx))))
            rationale[source_id(int(key))] = options
        result[row["id"]] = rationale
    return result


def supplied_records(ranked, limit=3):
    seen, selected = set(), []
    for sid, pid in ranked:
        if sid not in seen:
            seen.add(sid)
            selected.append((sid, pid))
            if len(selected) == limit:
                break
    return selected


def score_ranking(ranked, rationale, excerpts):
    """Only count a rationale if every complete annotated sentence is contained
    in one supplied owner-scoped passage excerpt from the annotated document.
    This is annotation text containment, not truth or semantic verification.
    """
    gold = set(rationale)
    def covered(records):
        for sid, pid in records:
            if sid not in rationale:
                continue
            excerpt = excerpts[(sid, pid)]
            if any(all(sentence in excerpt for sentence in option) for option in rationale[sid]):
                return True
        return False
    selected = supplied_records(ranked)
    source_ids = list(dict.fromkeys(sid for sid, _ in ranked))
    return dict(nonempty=bool(ranked),
                top1_gold=bool(gold & set(source_ids[:1])),
                top3_supplied_gold=bool(gold & {sid for sid, _ in selected}),
                top10_gold=bool(gold & set(source_ids)),
                top3_supplied_rationale=covered(selected),
                top10_rationale=covered(ranked),
                reciprocal_rank=next((1 / i for i, sid in enumerate(source_ids, 1) if sid in gold), 0),
                macro_recall=len(gold & set(source_ids)) / len(gold))


def verified_excerpts(session):
    rows = session.execute(
        select(EvidencePassage.source_id, EvidencePassage.id, EvidencePassage.text, EvidencePassage.content_hash)
        .join(EvidenceSource, EvidenceSource.id == EvidencePassage.source_id)
        .where(EvidenceSource.visibility == "private", EvidenceSource.owner_scope == OWNER))
    excerpts = {}
    for sid, pid, passage, digest in rows:
        if hashlib.sha256(passage.encode()).hexdigest() != digest:
            raise ValueError("stored passage hash mismatch")
        excerpts[(sid, pid)] = normalize(passage[:MAX_EXCERPT])
    return excerpts


def evaluate(session, cases, index, rationales, excerpts):
    metrics = {p: Counter() for p in POLICIES}
    latencies = {p: [] for p in POLICIES}
    for pos, (cid, query, _) in enumerate(cases):
        started = time.monotonic()
        strict = cached_search(session, query, return_records=True)
        strict_ms = (time.monotonic() - started) * 1000
        if pos < 3:
            if [r[0] for r in strict] != strict_search(session, query):
                raise ValueError("strict source parity failed")
            if cached_search(session, query, relax=True) != relaxed_search(session, query):
                raise ValueError("relaxed source parity failed")
        started = time.monotonic()
        relaxed = strict or cached_search(session, query, relax=True, return_records=True)
        relaxed_ms = strict_ms + (time.monotonic() - started) * 1000
        started = time.monotonic()
        bm25 = strict or index.search(query_terms(session, query))
        bm25_ms = strict_ms + (time.monotonic() - started) * 1000
        for policy, records, latency in zip(POLICIES, (strict, relaxed, bm25), (strict_ms, relaxed_ms, bm25_ms)):
            metrics[policy].update(score_ranking(records, rationales[cid], excerpts))
            latencies[policy].append(latency)
    return [{"policy": p, **{k: v for k, v in metrics[p].items() if k not in {"reciprocal_rank", "macro_recall"}},
             "mrr": metrics[p]["reciprocal_rank"] / len(cases),
             "macro_recall": metrics[p]["macro_recall"] / len(cases),
             "p50_ms": round(sorted(latencies[p])[math.ceil(.5 * len(cases))-1], 3),
             "p95_ms": round(sorted(latencies[p])[math.ceil(.95 * len(cases))-1], 3)}
            for p in POLICIES]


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
                passages = seed(session, documents)
                prepare_lexical_cache(session)
                started = time.monotonic()
                index = make_index(session)
                elapsed = time.monotonic() - started
                excerpts = verified_excerpts(session)
                if index.n != passages or len(excerpts) != passages or set(index.length) != set(excerpts):
                    raise ValueError("passage accounting mismatch")
                train_result = evaluate(session, train_cases, index, rationales, excerpts)
                dev_result = evaluate(session, dev_cases, index, rationales, excerpts)
            finally:
                session.rollback()
        with factory() as session:
            if session.scalar(select(func.count()).select_from(EvidenceSource)):
                raise ValueError("benchmark rollback failed")
        print(json.dumps({"archive_sha256": ARCHIVE_SHA256, "documents": len(documents), "passages": passages,
                          "terms": len(index.postings), "mean_normalized_length": index.avg,
                          "index_seconds": round(elapsed, 3), "k1": K1, "b": B,
                          "train": {"cases": len(train_cases), "metrics": train_result},
                          "dev": {"cases": len(dev_cases), "metrics": dev_result},
                          "scope": "lexical-only source and exact annotated sentence containment; no verdict"}, sort_keys=True))
        return 0
    except Exception:
        print("SciFact BM25 benchmark failed; verify isolated DB and pinned archive", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
