"""Embedding contracts and cache identity; CLIP is optional until weights are installed."""
import hashlib
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class EmbeddingIdentity:
    model: str
    revision: str
    dimension: int
    preprocessing_version: str

    def cache_key(self, content_hash: str, kind: str) -> str:
        value = f"{content_hash}\0{kind}\0{self.model}\0{self.revision}\0{self.preprocessing_version}"
        return hashlib.sha256(value.encode()).hexdigest()


class EmbeddingProvider(Protocol):
    identity: EmbeddingIdentity
    def embed_text(self, text: str) -> list[float]: ...
    def embed_image(self, image_path: str) -> list[float]: ...


class ClipProvider:
    """Lazy Sentence Transformers CLIP adapter; no download occurs until construction."""
    def __init__(self, model: str = "clip-ViT-B-32", revision: str = "default"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install sentence-transformers to enable local CLIP embeddings.") from exc
        self._model = SentenceTransformer(model, revision=revision)
        self.identity = EmbeddingIdentity(model, revision, self._model.get_sentence_embedding_dimension(), "clip-v1")

    def _checked(self, values) -> list[float]:
        vector = [float(value) for value in values]
        if len(vector) != self.identity.dimension or not all(value == value and abs(value) != float("inf") for value in vector):
            raise ValueError("invalid embedding vector")
        return vector

    def embed_text(self, text: str) -> list[float]:
        return self._checked(self._model.encode(text, normalize_embeddings=True))

    def embed_image(self, image_path: str) -> list[float]:
        from PIL import Image
        with Image.open(image_path) as image:
            return self._checked(self._model.encode(image, normalize_embeddings=True))
