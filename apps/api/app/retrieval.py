"""Visibility-scoped PostgreSQL lexical and vector evidence retrieval."""
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import and_, func, or_, select

from .embeddings import EmbeddingIdentity, validate_vector
from .models import EmbeddingCache, EvidenceEmbedding, EvidenceImage, EvidencePassage, EvidenceSource

MAX_RESULTS = 50
RRF_K = 60


@dataclass(frozen=True)
class RetrievalHit:
    source_id: UUID
    passage_id: UUID | None
    image_id: UUID | None
    title: str
    source_url: str
    passage_text: str | None
    caption: str | None
    score: float


def retrieve_evidence(session, *, owner_scope: str | None, identity: EmbeddingIdentity, query_vector, query_text: str = "", limit: int = 10, query_image_vector=None) -> list[RetrievalHit]:
    """Rank visible passages and images with reciprocal-rank fusion.

    A trusted caller supplies owner_scope. Public records are visible to all;
    private records require the matching owner. Similarity is not verification.
    """
    if not 1 <= limit <= MAX_RESULTS:
        raise ValueError(f"limit must be between 1 and {MAX_RESULTS}")
    if identity.dimension != 512:
        raise ValueError("retrieval requires 512-dimensional embeddings")
    vector = validate_vector(query_vector, identity.dimension)
    image_vector = validate_vector(query_image_vector, identity.dimension) if query_image_vector is not None else None
    visible = EvidenceSource.visibility == "public"
    if owner_scope:
        visible = or_(visible, and_(EvidenceSource.visibility == "private", EvidenceSource.owner_scope == owner_scope))
    candidate_limit = min(limit * 5, 250)
    rank = {}

    def add(rows):
        seen = set()
        for row in rows:
            key = (row.source_id, row.passage_id, row.image_id)
            if key in seen:
                continue
            seen.add(key)
            if key not in rank:
                rank[key] = [row, 0.0]
            rank[key][1] += 1.0 / (RRF_K + len(seen))

    compatible = and_(EmbeddingCache.model == identity.model, EmbeddingCache.revision == identity.revision, EmbeddingCache.preprocessing_version == identity.preprocessing_version, EmbeddingCache.dimension == identity.dimension)
    def vector_queries(query):
        distance = EmbeddingCache.vector.cosine_distance(query)
        passages = (select(EvidenceSource.id.label("source_id"), EvidencePassage.id.label("passage_id"), func.cast(None, EvidenceImage.id.type).label("image_id"), EvidenceSource.title, EvidenceSource.source_url, EvidencePassage.text.label("passage_text"), func.cast(None, EvidenceImage.caption.type).label("caption"), distance.label("distance"), func.row_number().over(partition_by=EvidencePassage.id, order_by=(distance, EmbeddingCache.id)).label("record_rank"))
            .join(EvidencePassage, EvidencePassage.source_id == EvidenceSource.id)
            .join(EvidenceEmbedding, EvidenceEmbedding.passage_id == EvidencePassage.id)
            .join(EmbeddingCache, EmbeddingCache.id == EvidenceEmbedding.cache_id)
            .where(visible, compatible, EmbeddingCache.modality == "text").subquery())
        images = (select(EvidenceSource.id.label("source_id"), func.cast(None, EvidencePassage.id.type).label("passage_id"), EvidenceImage.id.label("image_id"), EvidenceSource.title, EvidenceSource.source_url, func.cast(None, EvidencePassage.text.type).label("passage_text"), EvidenceImage.caption, distance.label("distance"), func.row_number().over(partition_by=EvidenceImage.id, order_by=(distance, EmbeddingCache.id)).label("record_rank"))
            .join(EvidenceImage, EvidenceImage.source_id == EvidenceSource.id)
            .join(EvidenceEmbedding, EvidenceEmbedding.image_id == EvidenceImage.id)
            .join(EmbeddingCache, EmbeddingCache.id == EvidenceEmbedding.cache_id)
            .where(visible, compatible, EmbeddingCache.modality == "image").subquery())
        fields = ("source_id", "passage_id", "image_id", "title", "source_url", "passage_text", "caption")
        passage_query = select(*(passages.c[name] for name in fields)).where(passages.c.record_rank == 1).order_by(passages.c.distance, passages.c.passage_id).limit(candidate_limit)
        image_query = select(*(images.c[name] for name in fields)).where(images.c.record_rank == 1).order_by(images.c.distance, images.c.image_id).limit(candidate_limit)
        return passage_query, image_query

    passage_query, image_query = vector_queries(vector)
    add(session.execute(passage_query).all())
    add(session.execute(image_query).all())
    if image_vector is not None:
        passage_query, image_query = vector_queries(image_vector)
        add(session.execute(passage_query).all())
        add(session.execute(image_query).all())
    if query_text.strip():
        document = func.to_tsvector("english", EvidencePassage.text)
        terms = func.plainto_tsquery("english", query_text)
        lexical = (select(EvidenceSource.id.label("source_id"), EvidencePassage.id.label("passage_id"), func.cast(None, EvidenceImage.id.type).label("image_id"), EvidenceSource.title, EvidenceSource.source_url, EvidencePassage.text.label("passage_text"), func.cast(None, EvidenceImage.caption.type).label("caption"))
            .join(EvidencePassage, EvidencePassage.source_id == EvidenceSource.id)
            .where(visible, document.op("@@")(terms))
            .order_by(func.ts_rank_cd(document, terms).desc(), EvidencePassage.id).limit(candidate_limit))
        add(session.execute(lexical).all())
    ordered = sorted(rank.values(), key=lambda item: (-item[1], str(item[0].source_id), str(item[0].passage_id), str(item[0].image_id)))[:limit]
    return [RetrievalHit(row.source_id, row.passage_id, row.image_id, row.title, row.source_url, row.passage_text, row.caption, score) for row, score in ordered]
