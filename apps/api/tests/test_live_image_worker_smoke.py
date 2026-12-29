import io
import os
import shutil
import uuid
from pathlib import Path

import pytest
from PIL import Image
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker

from app import live_image_worker_smoke as smoke
from app.embeddings import EmbeddingIdentity
from app.evidence_repository import UncertainCommitError
from app.models import EmbeddingCache, EvidenceSource, Investigation
from app.safe_fetch import FetchedSource
from app.web_discovery import DiscoveryLead

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
ARGS = ["--image-root", ".", "--image-path", "image.png", "--public-image-url", "https://example.test/image.png", "--model-cache", "cache"]


def test_requires_all_confirmations_before_loading_provider(monkeypatch):
    monkeypatch.setattr(smoke, "ClipProvider", lambda **kwargs: pytest.fail("must not load"))
    with pytest.raises(SystemExit):
        smoke.main(ARGS)


def test_missing_configuration_does_not_load_provider(monkeypatch, capsys):
    monkeypatch.delenv("POSTGRES_TEST_DATABASE_URL", raising=False)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    monkeypatch.setattr(smoke, "ClipProvider", lambda **kwargs: pytest.fail("must not load"))
    args = ARGS + ["--confirm-image-matches-url", "--confirm-disposable-database", "--confirm-external-request"]
    assert smoke.main(args) == 2
    assert "POSTGRES_TEST_DATABASE_URL" in capsys.readouterr().err


@pytest.mark.skipif(not DATABASE_URL, reason="PostgreSQL test URL required")
@pytest.mark.parametrize("uncertain", [False, True])
def test_runner_smoke_cleanup_and_uncertain_outcome(tmp_path, monkeypatch, uncertain):
    import app.discovery_service as service
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    token = uuid.uuid4().hex
    class Provider:
        identity = EmbeddingIdentity("smoke-test", token, 512, "v1")
        def segment_text(self, query): return [query]
        def embed_texts(self, texts): return [[1.0] + [0.0] * 511 for _ in texts]
        def embed_images(self, paths): return [[1.0] + [0.0] * 511 for _ in paths]
    class ImageProvider:
        def search_public_image(self, url, *, limit):
            return [DiscoveryLead("https://example.test/source", "Synthetic", "", "serpapi_lens")]
    stream = io.BytesIO(); Image.new("RGB", (4, 4), "blue").save(stream, format="PNG")
    root = tmp_path / "smoke"
    def temporary(**kwargs):
        root.mkdir()
        return str(root)
    monkeypatch.setattr(smoke.tempfile, "mkdtemp", temporary)
    actual_authorize = smoke.authorize_public_image
    seen = {}
    def authorize(factory_arg, investigation_id, owner, url):
        seen["owner"] = owner
        return actual_authorize(factory_arg, investigation_id, owner, url)
    monkeypatch.setattr(smoke, "authorize_public_image", authorize)
    original = service.discover_public_image_and_ingest
    def synthetic_search(url, **kwargs):
        if uncertain:
            raise UncertainCommitError("synthetic-operation")
        return original(url, **kwargs, fetch=lambda address: FetchedSource(address, "text/plain", b"synthetic image discovery smoke"))
    monkeypatch.setattr(service, "discover_public_image_and_ingest", synthetic_search)
    try:
        if uncertain:
            with pytest.raises(smoke.SmokeCleanupRequired) as exc:
                smoke.execute_smoke(factory, Provider(), ImageProvider(), stream.getvalue(), "image/png", "https://example.test/image.png")
            assert exc.value.owner == seen["owner"] and root.exists()
            with factory() as session:
                assert session.execute(select(Investigation).where(Investigation.owner_scope == seen["owner"])).scalar_one_or_none() is not None
        else:
            result = smoke.execute_smoke(factory, Provider(), ImageProvider(), stream.getvalue(), "image/png", "https://example.test/image.png")
            assert result["provider_request_completed"] and result["accepted"] == 1 and result["verdict"] is None
            assert not root.exists()
            with factory() as session:
                assert session.execute(select(Investigation).where(Investigation.owner_scope == seen["owner"])).scalar_one_or_none() is None
                assert session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == seen["owner"])).scalar_one_or_none() is None
    finally:
        with factory.begin() as session:
            if seen.get("owner"):
                session.execute(delete(Investigation).where(Investigation.owner_scope == seen["owner"]))
                session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == seen["owner"]))
            session.execute(delete(EmbeddingCache).where(EmbeddingCache.revision == token))
        if root.exists(): shutil.rmtree(root)
        factory.kw["bind"].dispose()
