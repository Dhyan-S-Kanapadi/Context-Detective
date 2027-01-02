import os
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import scifact_retrieval_benchmark as benchmark
from app.models import EvidenceSource, EvidencePassage


@pytest.mark.parametrize("url,confirmed", [
    ("postgresql+psycopg://u:p@127.0.0.1:5432/context_benchmark_scifact_test", False),
    ("postgresql+psycopg://u:p@db.example:5432/context_benchmark_scifact_test", True),
    ("postgresql+psycopg://u:p@127.0.0.1:5432/context_test", True),
    ("postgresql+psycopg://u:p@127.0.0.1:5432/context_benchmark_scifact_test?host=db.example", True),
    ("sqlite:///context_benchmark_scifact_test", True),
])
def test_requires_explicit_local_disposable_benchmark(url, confirmed):
    with pytest.raises(ValueError):
        benchmark.check_disposable(url, confirmed)


def test_disposable_url_accepts_explicit_local_database():
    benchmark.check_disposable("postgresql+psycopg://u:p@127.0.0.1:50123/context_benchmark_scifact_temp", True)


def test_bad_archive_rejected_before_unpacking(tmp_path):
    file = tmp_path / "bad.tar.gz"
    file.write_bytes(b"not the official dataset")
    with pytest.raises(ValueError, match="digest"):
        benchmark.load_archive(file, "train")
    with pytest.raises(ValueError, match="labeled"):
        benchmark.load_archive(file, "test")


def test_metrics_preserve_strict_hits_and_only_relax_empty_queries():
    first, second, wrong = [uuid.uuid4() for _ in range(3)]
    queries = []
    cases = [(1, "has strict", {first, second}), (2, "empty strict", {second}), (3, "no evidence", {wrong})]
    def strict(query):
        return [first, first, second] if query == "has strict" else []
    def relaxed(query):
        queries.append(query)
        return [second] if query == "empty strict" else []
    result = benchmark.stats(cases, strict, relaxed)
    assert queries == ["empty strict", "no evidence"]
    assert result["strict_empty"] == 2
    metrics = {(r["policy"], r["k_records"]): r for r in result["metrics"]}
    assert metrics[("strict", 1)]["macro_recall"] == pytest.approx(1/6)
    assert metrics[("strict", 5)]["macro_recall"] == pytest.approx(1/3)
    assert metrics[("zero-hit-or-fallback", 5)]["macro_recall"] == pytest.approx(2/3)
    assert metrics[("zero-hit-or-fallback", 5)]["any_gold_hits"] == 2


@pytest.mark.skipif(not os.getenv("POSTGRES_TEST_DATABASE_URL"), reason="PostgreSQL test URL required")
def test_postgres_fallback_uses_plain_query_and_excludes_other_owners():
    token = uuid.uuid4().hex
    factory = create_engine(os.environ["POSTGRES_TEST_DATABASE_URL"])
    query = f"{token} pine absentword"
    try:
        with Session(factory) as session:
            try:
                ids = []
                for owner, text in [(benchmark.OWNER, f"{token} pine"), ("other", query)]:
                    source = EvidenceSource(source_url="https://example.invalid/scifact-test/" + uuid.uuid4().hex,
                                            title="synthetic", source_identity=uuid.uuid4().hex,
                                            content_hash="a"*64, visibility="private", owner_scope=owner)
                    session.add(source)
                    session.flush()
                    ids.append(source.id)
                    session.add(EvidencePassage(source_id=source.id, position=0, text=text,
                                                content_hash="b"*64, chunking_version="test"))
                session.flush()
                assert benchmark.strict_search(session, query) == []
                assert ids[0] in benchmark.relaxed_search(session, query)
                assert ids[1] not in benchmark.relaxed_search(session, query)
                assert benchmark.relaxed_search(session, "the") == []
                assert ids[0] in benchmark.relaxed_search(session, f"{token} pine ''' | absentword")
                benchmark.prepare_lexical_cache(session)
                assert benchmark.cached_search(session, query) == benchmark.strict_search(session, query)
                assert benchmark.cached_search(session, query, relax=True) == benchmark.relaxed_search(session, query)
                assert benchmark.cached_search(session, "the", relax=True) == []
            finally:
                session.rollback()
    finally:
        factory.dispose()
