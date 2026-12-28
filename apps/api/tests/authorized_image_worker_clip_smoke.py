"""Offline real-CLIP worker smoke with synthetic image-search responses."""
import io
import os
import uuid

from PIL import Image

import app.discovery_service as service
from app.db import session_factory
from app.embeddings import ClipProvider
from app.live_image_worker_smoke import execute_smoke
from app.safe_fetch import FetchedSource
from app.web_discovery import DiscoveryLead


def main():
    factory = session_factory(os.environ["POSTGRES_TEST_DATABASE_URL"])
    provider = ClipProvider(cache_folder=os.environ.get("CLIP_TEST_MODEL_CACHE"))
    token = uuid.uuid4().hex
    calls = []
    class ImageProvider:
        def search_public_image(self, image_url, *, limit):
            calls.append((image_url, limit))
            return [DiscoveryLead("https://example.test/" + token, "Synthetic", "", "serpapi_lens")]
    original = service.discover_public_image_and_ingest
    def synthetic_discovery(url, **kwargs):
        return original(url, **kwargs, fetch=lambda address: FetchedSource(address, "text/plain", b"synthetic image discovery smoke"))
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(stream, format="PNG")
    try:
        service.discover_public_image_and_ingest = synthetic_discovery
        result = execute_smoke(factory, provider, ImageProvider(), stream.getvalue(), "image/png", "https://example.test/public.png")
        assert calls == [("https://example.test/public.png", 5)]
        assert result["provider_request_completed"] and result["accepted"] == 1 and result["verdict"] is None
        print("real CLIP authorized worker smoke: synthetic provider; accepted=1; verdict=none")
    finally:
        service.discover_public_image_and_ingest = original
        factory.kw["bind"].dispose()


if __name__ == "__main__":
    main()
