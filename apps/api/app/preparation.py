import hashlib
import io
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import imagehash
from PIL import Image, UnidentifiedImageError

from .image_formats import SUPPORTED_IMAGE_FORMATS, SUPPORTED_IMAGE_MEDIA
from .pipeline_types import PreparedClaim, QueryBundle
from .storage import MAX_UPLOAD_BYTES

MAX_IMAGE_PIXELS = 40_000_000
SUPPORTED_MEDIA = SUPPORTED_IMAGE_MEDIA


class ImageIntegrityError(ValueError):
    """The persisted input could not be safely verified against its metadata."""


@contextmanager
def prepare_claim_image(claim: str, image_path: str, image_sha256: str,
                        request_at: datetime, timezone: str, *,
                        expected_byte_size: int | None = None,
                        expected_media_type: str | None = None):
    """Load and hash bounded original bytes, then use that exact decoded image.

    No second path read is needed for image-query inference, even if the
    underlying storage file changes while the worker is running.
    """
    try:
        with Path(image_path).open("rb") as source:
            original = source.read(MAX_UPLOAD_BYTES + 1)
    except OSError as exc:
        raise ImageIntegrityError("uploaded image could not be read") from exc
    if (not original or len(original) > MAX_UPLOAD_BYTES
            or (expected_byte_size is not None and len(original) != expected_byte_size)
            or hashlib.sha256(original).hexdigest() != image_sha256):
        raise ImageIntegrityError("uploaded image does not match stored integrity metadata")

    try:
        with Image.open(io.BytesIO(original), formats=SUPPORTED_IMAGE_FORMATS) as image:
            media = SUPPORTED_MEDIA.get(image.format)
            if (media is None or (expected_media_type is not None and media != expected_media_type)
                    or image.width * image.height > MAX_IMAGE_PIXELS):
                raise ImageIntegrityError("unsupported or oversized uploaded image")
            image.verify()
        with Image.open(io.BytesIO(original), formats=SUPPORTED_IMAGE_FORMATS) as image:
            image.load()
            decoded = image.copy()
    except UnidentifiedImageError as exc:
        raise ImageIntegrityError("unsupported or invalid uploaded image") from exc
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageIntegrityError("uploaded image could not be safely decoded") from exc

    try:
        normalized = " ".join(claim.split())
        perceptual_hash = str(imagehash.phash(decoded))
        keywords = tuple(token.lower() for token in re.findall(r"[\w'-]+", normalized) if len(token) > 2)
        prepared = PreparedClaim(
            original_claim=claim, normalized_claim=normalized,
            request_at=request_at, timezone=timezone, image_reference=image_path,
            image_sha256=image_sha256, perceptual_hash=perceptual_hash,
        )
        yield QueryBundle(claim=prepared, keywords=keywords), decoded
    finally:
        decoded.close()


def prepare_claim(claim: str, image_path: str, image_sha256: str, request_at: datetime, timezone: str) -> QueryBundle:
    """Prepare neutral search inputs without inferring people, place, date, or event."""
    with prepare_claim_image(claim, image_path, image_sha256, request_at, timezone) as (bundle, _):
        return bundle
