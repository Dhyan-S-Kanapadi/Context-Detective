"""Local CLIP provider and version-aware embedding cache helpers."""
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from .models import EmbeddingCache, EvidenceEmbedding, EvidenceImage, EvidencePassage, EvidenceSource

MODEL = "sentence-transformers/clip-ViT-B-32"
REVISION = "afe976e3f4ea04b633edb0089a7e5088ddbe9212"
DIMENSION = 512
PREPROCESSING_VERSION = "clip-v1"
SEGMENTATION_VERSION = "clip-77-token-v1"


@dataclass(frozen=True)
class EmbeddingIdentity:
    model: str
    revision: str
    dimension: int
    preprocessing_version: str

    def cache_key(self, content_hash: str, modality: str) -> str:
        return hashlib.sha256(f"{content_hash}\0{modality}\0{self.model}\0{self.revision}\0{self.preprocessing_version}".encode()).hexdigest()


class EmbeddingProvider(Protocol):
    identity: EmbeddingIdentity
    text_token_limit: int
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...
    def embed_images(self, image_paths: list[str]) -> list[list[float]]: ...


def validate_vector(vector, dimension: int) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if len(values) != dimension or not all(math.isfinite(value) for value in values) or norm == 0:
        raise ValueError("embedding must have expected dimension, finite values, and nonzero norm")
    return [value / norm for value in values]


def segment_text(text: str, token_limit: int) -> list[str]:
    budget = token_limit - 2
    if budget < 1:
        raise ValueError("token limit must allow special tokens")
    words, output, current = text.split(), [], []
    for word in words:
        if len(current) == budget:
            output.append(" ".join(current)); current = []
        current.append(word)
    if current:
        output.append(" ".join(current))
    return output or [""]


class ClipProvider:
    """Lazy CPU-first Sentence Transformers adapter; weights load only here."""
    def __init__(self, model: str = MODEL, revision: str = REVISION, cache_folder: str | None = None, batch_size: int = 16, device: str = "cpu"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the embeddings extra to enable local CLIP embeddings.") from exc
        self._model = SentenceTransformer(model, revision=revision, cache_folder=cache_folder, device=device)
        self._model.eval(); self.batch_size = batch_size
        self.identity = EmbeddingIdentity(model, revision, self._model.get_sentence_embedding_dimension(), PREPROCESSING_VERSION)
        self.text_token_limit = int(getattr(self._model._first_module().processor.tokenizer, "model_max_length", 77))

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [validate_vector(row, self.identity.dimension) for row in self._model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)]

    def embed_images(self, image_paths: list[str]) -> list[list[float]]:
        from PIL import Image
        images = [Image.open(Path(path)).convert("RGB") for path in image_paths]
        try:
            return [validate_vector(row, self.identity.dimension) for row in self._model.encode(images, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)]
        finally:
            for image in images: image.close()


def cache_or_link(session, provider: EmbeddingProvider, content_hash: str, modality: str, vector, passage_id=None, image_id=None, segment_index=None):
    identity, key = provider.identity, provider.identity.cache_key(content_hash, modality)
    row = session.execute(select(EmbeddingCache).where(EmbeddingCache.cache_key == key)).scalar_one_or_none()
    if row is None:
        row = EmbeddingCache(cache_key=key, content_hash=content_hash, modality=modality, model=identity.model, revision=identity.revision, preprocessing_version=identity.preprocessing_version, dimension=identity.dimension, vector=validate_vector(vector, identity.dimension))
        session.add(row)
        try: session.flush()
        except IntegrityError:
            session.rollback(); row = session.execute(select(EmbeddingCache).where(EmbeddingCache.cache_key == key)).scalar_one()
    if passage_id is not None or image_id is not None:
        session.add(EvidenceEmbedding(cache_id=row.id, passage_id=passage_id, image_id=image_id, segment_index=segment_index, segmentation_version=SEGMENTATION_VERSION if passage_id else None))
        try: session.flush()
        except IntegrityError: session.rollback()
    return row


def _cached(session, provider, content_hash, modality):
    return session.execute(select(EmbeddingCache).where(EmbeddingCache.cache_key == provider.identity.cache_key(content_hash, modality))).scalar_one_or_none()


def embed_source(factory, provider: EmbeddingProvider, store, source_identity: str, visibility: str, owner_scope: str | None):
    """Embed one scoped source; inference occurs before short write transactions."""
    with factory() as session:
        source = session.execute(select(EvidenceSource).where(EvidenceSource.source_identity == source_identity, EvidenceSource.visibility == visibility, EvidenceSource.owner_scope == owner_scope)).scalar_one_or_none()
        if source is None:
            raise ValueError("source is not visible in the requested scope")
        passages = list(session.execute(select(EvidencePassage).where(EvidencePassage.source_id == source.id).order_by(EvidencePassage.position)).scalars())
        images = list(session.execute(select(EvidenceImage).where(EvidenceImage.source_id == source.id)).scalars())
    created = reused = failed = 0
    for passage in passages:
        for index, text in enumerate(segment_text(passage.text, provider.text_token_limit)):
            content_hash = hashlib.sha256(text.encode()).hexdigest()
            with factory() as session:
                cached = _cached(session, provider, content_hash, "text")
            vector = cached.vector if cached is not None else provider.embed_texts([text])[0]
            with factory.begin() as session:
                cache_or_link(session, provider, content_hash, "text", vector, passage_id=passage.id, segment_index=index)
            reused += cached is not None; created += cached is None
    for image in images:
        with factory() as session:
            cached = _cached(session, provider, image.content_hash, "image")
        vector = cached.vector if cached is not None else provider.embed_images([str(store.root / image.storage_key)])[0]
        with factory.begin() as session:
            cache_or_link(session, provider, image.content_hash, "image", vector, image_id=image.id)
        reused += cached is not None; created += cached is None
    return {"created": created, "reused": reused, "failed": failed, "model": provider.identity.__dict__}
