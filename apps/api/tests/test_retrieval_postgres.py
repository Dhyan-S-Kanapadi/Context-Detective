import os
import uuid

import pytest
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker

from app.embeddings import EmbeddingIdentity, cache_or_link
from app.models import EmbeddingCache, EvidenceImage, EvidencePassage, EvidenceSource
from app.retrieval import retrieve_evidence

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="PostgreSQL test URL required")


def test_hybrid_retrieval_filters_private_evidence_and_model_space():
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    identity = EmbeddingIdentity("retrieval-test", token, 512, "v1")
    provider = type("Provider", (), {"identity": identity})()
    source_ids = []
    try:
        with factory.begin() as session:
            for scope, owner, phrase in [("public", None, "unique lexicalterm"), ("private", "alice", "alice confidential"), ("private", "bob", "bob confidential")]:
                source = EvidenceSource(source_url="https://example.test/" + token, source_identity=uuid.uuid4().hex, title=phrase, content_hash="a" * 64, visibility=scope, owner_scope=owner)
                session.add(source); session.flush(); source_ids.append(source.id)
                passage = EvidencePassage(source_id=source.id, position=0, text=phrase, content_hash="b" * 64, chunking_version="test")
                session.add(passage); session.flush()
                cache_or_link(session, provider, uuid.uuid4().hex * 2, "text", [1.0] + [0.0] * 511, passage_id=passage.id, segment_index=0)
        with factory() as session:
            hits = retrieve_evidence(session, owner_scope="alice", identity=identity, query_vector=[1.0] + [0.0] * 511, query_text="lexicalterm")
            assert {hit.title for hit in hits} == {"unique lexicalterm", "alice confidential"}
            assert hits[0].title == "unique lexicalterm"
            anonymous = retrieve_evidence(session, owner_scope=None, identity=identity, query_vector=[1.0] + [0.0] * 511)
            assert [hit.title for hit in anonymous] == ["unique lexicalterm"]
            other_model = retrieve_evidence(session, owner_scope=None, identity=EmbeddingIdentity("other", token, 512, "v1"), query_vector=[1.0] + [0.0] * 511)
            assert other_model == []
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(source_ids)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_retrieval_rejects_invalid_query():
    with pytest.raises(ValueError):
        retrieve_evidence(None, owner_scope=None, identity=EmbeddingIdentity("x", "v", 512, "v"), query_vector=[0.0] * 512)
    with pytest.raises(ValueError):
        retrieve_evidence(None, owner_scope=None, identity=EmbeddingIdentity("x", "v", 512, "v"), query_vector=[1.0] + [0.0] * 511, query_image_vector=[0.0] * 512)


def test_multiple_segments_do_not_crowd_out_other_passages():
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    identity = EmbeddingIdentity("segment-crowding-test", token, 512, "v1")
    provider = type("Provider", (), {"identity": identity})()
    source_ids = []
    try:
        with factory.begin() as session:
            for title, count, values in [("many segments", 12, [1.0, 0.0]), ("other source", 1, [0.9, 0.1])]:
                source = EvidenceSource(source_url="https://example.test/" + uuid.uuid4().hex, source_identity=uuid.uuid4().hex, title=title, content_hash="a" * 64, visibility="private", owner_scope=token)
                session.add(source); session.flush(); source_ids.append(source.id)
                passage = EvidencePassage(source_id=source.id, position=0, text=title, content_hash="b" * 64, chunking_version="test")
                session.add(passage); session.flush()
                for index in range(count):
                    cache_or_link(session, provider, uuid.uuid4().hex * 2, "text", values + [0.0] * 510, passage_id=passage.id, segment_index=index)
        with factory() as session:
            hits = retrieve_evidence(session, owner_scope=token, identity=identity, query_vector=[1.0, 0.0] + [0.0] * 510, limit=2)
            assert [hit.title for hit in hits] == ["many segments", "other source"]
            assert retrieve_evidence(session, owner_scope="other-owner", identity=identity, query_vector=[1.0, 0.0] + [0.0] * 510, limit=2) == []
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(source_ids)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_image_vector_retrieval_preserves_caption():
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    identity = EmbeddingIdentity("image-test", token, 512, "v1")
    provider = type("Provider", (), {"identity": identity})()
    try:
        with factory.begin() as session:
            source = EvidenceSource(source_url="https://example.test/" + token, source_identity=token, title="synthetic image", content_hash="a" * 64, visibility="public")
            session.add(source); session.flush(); source_id = source.id
            image = EvidenceImage(source_id=source_id, storage_key="original/test", content_hash="b" * 64, mime_type="image/png", width=2, height=2, caption="synthetic caption")
            session.add(image); session.flush(); image_id = image.id
            cache_or_link(session, provider, uuid.uuid4().hex * 2, "image", [1.0] + [0.0] * 511, image_id=image_id)
        with factory() as session:
            hits = retrieve_evidence(session, owner_scope=None, identity=identity, query_vector=[1.0] + [0.0] * 511)
            assert len(hits) == 1
            assert hits[0].image_id == image_id and hits[0].caption == "synthetic caption"
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.source_identity == token))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_image_query_changes_fused_ranking():
    """Handcrafted vectors check wiring; they are not a quality benchmark."""
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    identity = EmbeddingIdentity("image-fusion-test", token, 512, "v1")
    provider = type("Provider", (), {"identity": identity})()
    source_ids = []
    cases = [("balanced", [0.8, 0.6]), ("image match", [0.0, 1.0]), ("text match", [0.9, 0.1])]
    try:
        with factory.begin() as session:
            for title, values in cases:
                source = EvidenceSource(source_url="https://example.test/" + uuid.uuid4().hex, source_identity=uuid.uuid4().hex, title=title, content_hash="a" * 64, visibility="public")
                session.add(source); session.flush(); source_ids.append(source.id)
                image = EvidenceImage(source_id=source.id, storage_key="original/test", content_hash="b" * 64, mime_type="image/png", width=2, height=2)
                session.add(image); session.flush()
                cache_or_link(session, provider, uuid.uuid4().hex * 2, "image", values + [0.0] * 510, image_id=image.id)
        with factory() as session:
            text_only = retrieve_evidence(session, owner_scope=None, identity=identity, query_vector=[1.0, 0.0] + [0.0] * 510)
            fused = retrieve_evidence(session, owner_scope=None, identity=identity, query_vector=[1.0, 0.0] + [0.0] * 510, query_image_vector=[0.0, 1.0] + [0.0] * 510)
        assert [hit.title for hit in text_only] == ["text match", "balanced", "image match"]
        assert {hit.title for hit in fused[:2]} == {"image match", "text match"}
        assert fused[0].score == pytest.approx(fused[1].score)
        assert fused[2].title == "balanced"
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(source_ids)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_retrieval_evaluation_cli_uses_postgres(tmp_path, monkeypatch, capsys):
    import json
    from app import retrieval_eval
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    owner = "owner-" + token
    class Provider:
        identity = EmbeddingIdentity("eval-cli-test", token, 512, "v1")
        def __init__(self, cache_folder): pass
        def segment_text(self, query): return [query]
        def embed_texts(self, texts): return [[1.0] + [0.0] * 511 for _ in texts]
    provider = Provider(None)
    with factory.begin() as session:
        source = EvidenceSource(source_url="https://example.test/" + token, source_identity=token, title="synthetic evaluation", content_hash="a" * 64, visibility="private", owner_scope=owner)
        session.add(source); session.flush(); source_id = source.id
        passage = EvidencePassage(source_id=source.id, position=0, text="synthetic evaluation query", content_hash="b" * 64, chunking_version="eval")
        session.add(passage); session.flush()
        cache_or_link(session, provider, uuid.uuid4().hex * 2, "text", [1.0] + [0.0] * 511, passage_id=passage.id, segment_index=0)
    dataset = tmp_path / "cases.json"
    dataset.write_text(json.dumps([{"query": "synthetic evaluation query", "owner_scope": owner, "expected_source_ids": [str(source_id)]}]), encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.setattr(retrieval_eval, "ClipProvider", Provider)
    try:
        assert retrieval_eval.main(["--dataset", str(dataset), "--model-cache", "unused"]) == 0
        output = capsys.readouterr()
        result = json.loads(output.out)
        assert result["cases"] == 1 and result["macro_recall_at_k"] == 1.0 and result["mrr_at_k"] == 1.0
        assert owner not in output.out and str(source_id) not in output.out
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id == source_id))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_synthetic_retrieval_recall_at_one():
    """Tiny deterministic sanity evaluation, not a real-world benchmark."""
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    identity = EmbeddingIdentity("synthetic-eval", token, 512, "v1")
    provider = type("Provider", (), {"identity": identity})()
    source_ids = []
    cases = [("red kite", 0), ("blue umbrella", 1), ("green bicycle", 2)]
    try:
        with factory.begin() as session:
            for label, axis in cases:
                source = EvidenceSource(source_url=f"https://example.test/{token}/{axis}", source_identity=uuid.uuid4().hex, title=label, content_hash="a" * 64, visibility="public")
                session.add(source); session.flush(); source_ids.append(source.id)
                passage = EvidencePassage(source_id=source.id, position=0, text=f"Synthetic evidence about a {label}.", content_hash="b" * 64, chunking_version="test")
                session.add(passage); session.flush()
                vector = [0.0] * 512; vector[axis] = 1.0
                cache_or_link(session, provider, uuid.uuid4().hex * 2, "text", vector, passage_id=passage.id, segment_index=0)
        matched = 0
        with factory() as session:
            for index, (query, axis) in enumerate(cases):
                vector = [0.0] * 512; vector[axis] = 1.0
                hits = retrieve_evidence(session, owner_scope=None, identity=identity, query_vector=vector, query_text=query, limit=1)
                matched += bool(hits and hits[0].source_id == source_ids[index])
        assert matched == len(cases), f"synthetic recall@1: {matched}/{len(cases)}"
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(source_ids)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_synthetic_overlapping_evidence_and_owner_boundaries():
    """Controlled counterexamples: shared words, related events, private sources."""
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    identity = EmbeddingIdentity("overlap-eval", token, 512, "v1")
    provider = type("Provider", (), {"identity": identity})()
    cases = [
        ("harbor flood 2020", "A harbor flooded in 2020 after a storm.", "public", None, [1.0, 0.1]),
        ("harbor flood 2023", "A harbor flooded in 2023 after a storm.", "public", None, [0.7, 0.7]),
        ("inland flood 2020", "An inland village flooded in 2020 after rain.", "public", None, [0.5, 0.8]),
        ("private harbor", "A harbor flooded in 2020 after a storm.", "private", "other-owner", [1.0, 0.0]),
    ]
    ids = []
    try:
        with factory.begin() as session:
            for title, text, visibility, owner, values in cases:
                source = EvidenceSource(source_url=f"https://example.test/{uuid.uuid4().hex}", source_identity=uuid.uuid4().hex, title=title, content_hash="a" * 64, visibility=visibility, owner_scope=owner)
                session.add(source); session.flush(); ids.append(source.id)
                passage = EvidencePassage(source_id=source.id, position=0, text=text, content_hash="b" * 64, chunking_version="eval")
                session.add(passage); session.flush()
                cache_or_link(session, provider, uuid.uuid4().hex * 2, "text", values + [0.0] * 510, passage_id=passage.id, segment_index=0)
        with factory() as session:
            hits = retrieve_evidence(session, owner_scope="requesting-owner", identity=identity, query_vector=[1.0, 0.0] + [0.0] * 510, query_text="harbor flooded 2020 storm", limit=3)
            titles = [hit.title for hit in hits]
            assert "private harbor" not in titles
            assert "harbor flood 2020" in titles
            assert len(titles) == len(set(titles))
            print(f"synthetic overlap: target rank={titles.index('harbor flood 2020') + 1}; private leaks=0; returned={len(titles)}")
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(ids)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))


def test_image_origins_deduplicate_sources_and_filter_owner_model_and_modality():
    from app.retrieval import retrieve_image_origins
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    identity = EmbeddingIdentity("origin-test", token, 512, "v1")
    provider = type("Provider", (), {"identity": identity})()
    incompatible = type("Provider", (), {"identity": EmbeddingIdentity("other", token, 512, "v1")})()
    source_ids = []
    nearest_ids = []
    try:
        with factory.begin() as session:
            for title, visibility, owner, count, values, model, modality in [
                ("many", "private", token, 12, [1.0,0.0], provider,"image"),
                ("public second", "public", None, 1, [.8,.2], provider,"image"),
                ("private other", "private","other",1,[1.0,0.0],provider,"image"),
                ("wrong model", "private",token,1,[1.0,0.0],incompatible,"image"),
                ("wrong modality", "private",token,1,[1.0,0.0],provider,"text"),
                ("stale embedding", "private",token,1,[1.0,0.0],provider,"image"),
            ]:
                source=EvidenceSource(source_url="https://example.test/"+uuid.uuid4().hex,
                    source_identity=uuid.uuid4().hex,title=title,content_hash="a"*64,
                    visibility=visibility,owner_scope=owner)
                session.add(source);session.flush();source_ids.append(source.id)
                for index in range(count):
                    digest=uuid.uuid4().hex*2
                    image=EvidenceImage(source_id=source.id,storage_key=f"original/{index}",
                          content_hash=digest,mime_type="image/png",width=2,height=2,caption=title)
                    session.add(image);session.flush()
                    cache_or_link(session,model,uuid.uuid4().hex*2 if title=="stale embedding" else digest,
                                  modality,values+[0.0]*510,image_id=image.id)
                    if title=="many": nearest_ids.append(image.id)
        with factory() as session:
            hits=retrieve_image_origins(session,owner_scope=token,identity=identity,
                                        query_image_vector=[1.,0.]+[0.]*510,limit=2)
            assert [hit.title for hit in hits]==["many","public second"]
            assert hits[0].image_id==min(nearest_ids)
            assert hits[0].cosine_similarity==pytest.approx(1.0)
            assert [hit.title for hit in retrieve_image_origins(session,owner_scope=None,identity=identity,
                        query_image_vector=[1.,0.]+[0.]*510,limit=2)]==["public second"]
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.id.in_(source_ids)))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision==token))
