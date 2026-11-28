import hashlib
import re
from datetime import datetime
from pathlib import Path

import imagehash
from PIL import Image

from .pipeline_types import PreparedClaim, QueryBundle


def prepare_claim(claim: str, image_path: str, image_sha256: str, request_at: datetime, timezone: str) -> QueryBundle:
    """Prepare neutral search inputs without inferring people, place, date, or event."""
    normalized = " ".join(claim.split())
    with Image.open(Path(image_path)) as image:
        perceptual_hash = str(imagehash.phash(image))
    keywords = tuple(token.lower() for token in re.findall(r"[\w'-]+", normalized) if len(token) > 2)
    prepared = PreparedClaim(
        original_claim=claim,
        normalized_claim=normalized,
        request_at=request_at,
        timezone=timezone,
        image_reference=image_path,
        image_sha256=image_sha256,
        perceptual_hash=perceptual_hash,
    )
    return QueryBundle(claim=prepared, keywords=keywords)
