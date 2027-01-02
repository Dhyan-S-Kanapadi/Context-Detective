"""Isolated SciFact text retrieval diagnostic; no model or factual verdict.

Evaluates the actual strict lexical component of stored retrieval with an empty
embedding cache and an experimental recall fallback. SciFact abstracts and
annotations are public benchmark data, never evidence for customer claims.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import uuid

from sqlalchemy import Text, cast, func, insert, select, text
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.engine import make_url

from .db import session_factory
from .embeddings import EmbeddingIdentity
from .ingestion import CHUNKING_VERSION, chunk_article
from .models import EmbeddingCache, EvidenceSource, EvidencePassage, Investigation
from .retrieval import retrieve_evidence

ARCHIVE_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
ARCHIVE_BYTES_MAX = 4_000_000
FILES = {
    "corpus": ("data/corpus.jsonl", 8_307_875, "b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62"),
    "train": ("data/claims_train.jsonl", 175_616, "f4c8fa82d8bd0653a9cc8d61a6ea48c25eacea64e90af5dbf390ebb1b74372f0"),
    "dev": ("data/claims_dev.jsonl", 65_007, "86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217"),
}
SEED = "context-detective-scifact-lexical-v1"
NAMESPACE = uuid.UUID("5e84ceb5-285a-4c65-87b0-81f27044f974")
OWNER = "scifact-benchmark-private"
LIMIT = 10
IDENTITY = EmbeddingIdentity("benchmark-no-embeddings", SEED, 512, "v1")
VECTOR = [1.0] + [0.0] * 511  # Required API argument; no matching vector rows exist.


def digest(value):
    return hashlib.sha256(value).hexdigest()


def source_id(doc_id):
    return uuid.uuid5(NAMESPACE, str(doc_id))


def load_archive(path, split):
    if split not in {"train", "dev"}:
        raise ValueError("only labeled train/dev splits are supported")
    with Path(path).open("rb") as f:
        raw = f.read(ARCHIVE_BYTES_MAX + 1)
    if len(raw) > ARCHIVE_BYTES_MAX or digest(raw) != ARCHIVE_SHA256:
        raise ValueError("SciFact archive digest/size mismatch")
    def read_member(archive, key):
        name, size, sha = FILES[key]
        member = archive.getmember(name)
        if not member.isfile() or member.size != size:
            raise ValueError("unexpected SciFact member metadata")
        with archive.extractfile(member) as f:
            data = f.read(size + 1)
        if len(data) != size or digest(data) != sha:
            raise ValueError("SciFact member digest mismatch")
        return [json.loads(line) for line in data.splitlines() if line.strip()]
    # No extraction to filesystem, no hidden test labels, no train/dev mixing.
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        return read_member(archive, "corpus"), read_member(archive, split)


def prepare(corpus, claims, split):
    expected = {"train": (809, 505), "dev": (300, 188)}
    if len(corpus) != 5183 or len(claims) != expected[split][0]:
        raise ValueError("unexpected corpus/claim count")
    documents = {}
    for row in corpus:
        did, title, abstract = row["doc_id"], row["title"], row["abstract"]
        if (type(did) is not int or did < 1 or did in documents or not isinstance(title, str)
                or not title.strip() or not isinstance(abstract, list) or not abstract
                or any(not isinstance(s, str) or not s.strip() for s in abstract)):
            raise ValueError("invalid corpus record")
        body = " ".join(abstract)
        documents[did] = (title, body)
    seen = set()
    grounded = []
    for row in claims:
        cid, query, gold = row["id"], row["claim"], row["evidence"]
        if (type(cid) is not int or cid in seen or not isinstance(query, str)
                or not 1 <= len(query) <= 2000 or not query.strip() or not isinstance(gold, dict)):
            raise ValueError("invalid claim record")
        seen.add(cid)
        if not gold:
            continue  # Missing gold documents are not negative retrieval labels.
        ids = {int(key) for key in gold}
        if not ids <= documents.keys():
            raise ValueError("gold document missing from corpus")
        grounded.append((cid, query, frozenset(source_id(did) for did in ids)))
    if len(grounded) != expected[split][1]:
        raise ValueError("unexpected annotated claim count")
    if split == "train":
        # Predeclared bounded development subset; no predictions or labels select it.
        grounded = sorted(grounded, key=lambda c: digest(f"{SEED}:{c[0]}".encode()))[:100]
    return documents, grounded


def check_disposable(url, confirmed):
    parsed = make_url(url)
    if (not confirmed or parsed.get_backend_name() != "postgresql"
            or parsed.host != "127.0.0.1" or not parsed.port
            or not re.fullmatch(r"context_benchmark_scifact_[a-z0-9_]+", parsed.database or "")
            or parsed.query):
        raise ValueError("explicit new isolated loopback SciFact benchmark database required")


def seed(session, documents):
    for model in (EvidenceSource, EmbeddingCache, Investigation):
        if session.scalar(select(func.count()).select_from(model)):
            raise ValueError("benchmark database must be empty")
    sources, passages = [], []
    for did, (title, body) in documents.items():
        sid = source_id(did)
        sources.append(dict(id=sid, owner_scope=OWNER, visibility="private", source_url=f"https://example.invalid/scifact/{did}",
                            title=title, source_identity=str(did), content_hash=digest(body.encode())))
        for pos, passage in enumerate(chunk_article(body)):
            passages.append(dict(id=uuid.uuid5(sid, str(pos)), source_id=sid, position=pos, text=passage,
                                 content_hash=digest(passage.encode()), chunking_version=CHUNKING_VERSION))
    session.execute(insert(EvidenceSource), sources)
    session.execute(insert(EvidencePassage), passages)
    session.flush()
    return len(passages)


def strict_search(session, query):
    return [hit.source_id for hit in retrieve_evidence(session, owner_scope=OWNER, identity=IDENTITY,
                                                        query_vector=VECTOR, query_text=query, limit=LIMIT)]


def relaxed_search(session, query):
    """Experimental only: OR quoted PostgreSQL-normalized terms after zero strict hits.

    plainto_tsquery treats claim operators as plain text. The controlled change
    from conjunction to disjunction operates on PostgreSQL's serialized query,
    never on raw input and never on SQL source text. Require >=2 lexemes.
    """
    strict = func.plainto_tsquery("english", query)
    terms = cast(func.replace(cast(strict, Text), " & ", " | "), TSQUERY)
    document = func.to_tsvector("english", EvidencePassage.text)
    rows = session.execute(select(EvidenceSource.id).join(EvidencePassage, EvidencePassage.source_id == EvidenceSource.id)
        .where(EvidenceSource.visibility == "private", EvidenceSource.owner_scope == OWNER,
               func.numnode(strict) >= 3, document.op("@@")(terms))
        .order_by(func.ts_rank_cd(document, terms).desc(), EvidencePassage.id).limit(LIMIT)).scalars().all()
    return list(rows)


def prepare_lexical_cache(session):
    # Benchmark-only acceleration: ranking semantics are unchanged, but the
    # same document tsvectors do not have to be reparsed hundreds of times.
    # The temporary table exists only within this disposable transaction.
    session.execute(text("""
        CREATE TEMP TABLE scifact_lexical_cache ON COMMIT DROP AS
        SELECT s.id AS source_id, p.id AS passage_id,
               to_tsvector('english', p.text) AS document
        FROM evidence_sources s JOIN evidence_passages p ON p.source_id = s.id
        WHERE s.visibility = 'private' AND s.owner_scope = :owner
    """), {"owner": OWNER})
    session.execute(text("CREATE INDEX ON scifact_lexical_cache USING gin(document)"))
    session.execute(text("ANALYZE scifact_lexical_cache"))


def cached_search(session, query, *, relax=False, return_records=False):
    # Only these fixed SQL fragments are selected by code. Claim text remains
    # bound data. This compares the same lexical scoring over cached tsvectors.
    query_expression = ("CAST(replace(CAST(strict AS text), ' & ', ' | ') AS tsquery)"
                        if relax else "strict")
    node_filter = "AND numnode(strict) >= 3" if relax else ""
    result = session.execute(text(f"""
        WITH query_terms AS (SELECT plainto_tsquery('english', :query) AS strict),
        terms AS (SELECT strict, {query_expression} AS search FROM query_terms)
        SELECT source_id, passage_id FROM scifact_lexical_cache CROSS JOIN terms
        WHERE document @@ search {node_filter}
        ORDER BY ts_rank_cd(document, search) DESC, passage_id LIMIT :limit
    """), {"query": query, "limit": LIMIT})
    return list(result.tuples()) if return_records else list(result.scalars())


def stats(cases, strict, relaxed):
    """Metrics over *retrieved record limits*, then source deduplication as in API."""
    rows = {policy: {k: [] for k in (1, 5, 10)} for policy in ("strict", "zero-hit-or-fallback")}
    zero_strict = 0
    for _, query, gold in cases:
        baseline = strict(query)
        zero_strict += not baseline
        candidate = baseline if baseline else relaxed(query)
        for policy, ranked in (("strict", baseline), ("zero-hit-or-fallback", candidate)):
            for k, scores in rows[policy].items():
                sources = list(dict.fromkeys(ranked[:k]))
                matches = gold.intersection(sources)
                rr = next((1/i for i, sid in enumerate(sources, 1) if sid in gold), 0)
                scores.append((len(matches) / len(gold), bool(matches), rr, bool(sources)))
    return {"cases": len(cases), "strict_empty": zero_strict,
            "metrics": [{"policy": p, "k_records": k, "macro_recall": sum(x[0] for x in s)/len(s),
                         "any_gold_hits": sum(x[1] for x in s), "mrr": sum(x[2] for x in s)/len(s),
                         "nonempty": sum(x[3] for x in s)} for p, values in rows.items() for k, s in values.items()]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--confirm-disposable", action="store_true")
    args = parser.parse_args(argv)
    try:
        url = os.environ.get("DATABASE_URL", "")
        check_disposable(url, args.confirm_disposable)
        documents, cases = prepare(*load_archive(args.archive, args.split), args.split)
        factory = session_factory(url)
        with factory() as session:
            try:
                passage_count = seed(session, documents)
                prepare_lexical_cache(session)
                # Frozen parity checks on the first three queries of each split,
                # before scoring. Both actual SQL paths must match cached ranking.
                for _, query, _ in cases[:3]:
                    if strict_search(session, query) != cached_search(session, query):
                        raise ValueError("strict cached ranking differs from runtime retrieval")
                    if relaxed_search(session, query) != cached_search(session, query, relax=True):
                        raise ValueError("relaxed cached ranking differs from experimental query")
                result = stats(cases, lambda query: cached_search(session, query),
                               lambda query: cached_search(session, query, relax=True))
            finally:
                session.rollback()
        with factory() as session:
            if session.scalar(select(func.count()).select_from(EvidenceSource)):
                raise ValueError("benchmark rollback did not leave the database empty")
        print(json.dumps(result | {"archive_sha256": ARCHIVE_SHA256, "split": args.split, "corpus_documents": len(documents),
                                  "passages": passage_count, "query_parity_checks": 3, "scope": "lexical-only annotated-document retrieval; no vector rows, no verdict"}, sort_keys=True))
        return 0
    except Exception:
        print("SciFact retrieval benchmark failed; verify archive and fresh isolated database", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
