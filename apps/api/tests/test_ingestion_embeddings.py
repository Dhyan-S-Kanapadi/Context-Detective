from pathlib import Path

import pytest

from app.embeddings import EmbeddingIdentity
from app.ingestion import parse_manifest_record


def test_manifest_rejects_paths_outside_manifest_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        parse_manifest_record({"source_url": "https://example.com/a", "title": "a", "article_text": "b", "image_path": "../outside.png"}, tmp_path)


def test_embedding_cache_key_changes_for_model_or_preprocessing() -> None:
    first = EmbeddingIdentity("clip-a", "r1", 3, "v1")
    assert first.cache_key("a" * 64, "text") != EmbeddingIdentity("clip-b", "r1", 3, "v1").cache_key("a" * 64, "text")
    assert first.cache_key("a" * 64, "text") != EmbeddingIdentity("clip-a", "r1", 3, "v2").cache_key("a" * 64, "text")
