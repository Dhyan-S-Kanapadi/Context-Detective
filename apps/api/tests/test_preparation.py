import hashlib
from datetime import datetime, timezone

import pytest

from PIL import Image

from app.preparation import ImageIntegrityError, prepare_claim, prepare_claim_image


def test_prepare_claim_preserves_original_without_inventing_context(tmp_path) -> None:
    image_path = tmp_path / "image.png"
    Image.new("RGB", (4, 4), "blue").save(image_path)

    result = prepare_claim(
        "  A photo from somewhere   ",
        str(image_path),
        hashlib.sha256(image_path.read_bytes()).hexdigest(),
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        "UTC",
    )

    assert result.claim.original_claim == "  A photo from somewhere   "
    assert result.claim.normalized_claim == "A photo from somewhere"
    assert result.claim.extraction_method == "claim_only"
    assert result.claim.extracted_text is None
    assert result.claim.perceptual_hash
    assert result.claim.limitations == ("No OCR or vision provider configured.",)
    assert result.claimed_dates == ()
    assert result.claimed_locations == ()


def test_preparation_rejects_changed_bytes(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (4, 4), "blue").save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    Image.new("RGB", (4, 4), "red").save(path)
    with pytest.raises(ImageIntegrityError, match="integrity metadata"):
        prepare_claim("claim", str(path), digest, datetime.now(timezone.utc), "UTC")


@pytest.mark.parametrize("size_offset, media", [(1, "image/png"), (0, "image/jpeg")])
def test_preparation_checks_persisted_size_and_media(tmp_path, size_offset, media):
    path = tmp_path / "image.png"
    Image.new("RGB", (4, 4), "blue").save(path)
    original = path.read_bytes()
    with pytest.raises(ImageIntegrityError):
        with prepare_claim_image("claim", str(path), hashlib.sha256(original).hexdigest(),
                                 datetime.now(timezone.utc), "UTC",
                                 expected_byte_size=len(original) + size_offset,
                                 expected_media_type=media):
            pytest.fail("incorrect metadata was accepted")


def test_verified_image_snapshot_does_not_follow_file_replacement(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (4, 4), "blue").save(path)
    original = path.read_bytes()
    with prepare_claim_image("claim", str(path), hashlib.sha256(original).hexdigest(),
                             datetime.now(timezone.utc), "UTC") as (bundle, decoded):
        Image.new("RGB", (4, 4), "red").save(path)
        assert decoded.getpixel((0, 0)) == (0, 0, 255)
        assert bundle.claim.image_sha256 == hashlib.sha256(original).hexdigest()


def test_preparation_rejects_unsupported_format(tmp_path):
    path = tmp_path / "image.gif"
    Image.new("RGB", (4, 4), "blue").save(path)
    with pytest.raises(ImageIntegrityError, match="unsupported"):
        prepare_claim("claim", str(path), hashlib.sha256(path.read_bytes()).hexdigest(),
                      datetime.now(timezone.utc), "UTC")


def test_preparation_rejects_oversized_byte_stream(tmp_path, monkeypatch):
    import app.preparation as preparation
    path = tmp_path / "image.png"
    Image.new("RGB", (4, 4), "blue").save(path)
    monkeypatch.setattr(preparation, "MAX_UPLOAD_BYTES", 16)
    with pytest.raises(ImageIntegrityError, match="integrity metadata"):
        prepare_claim("claim", str(path), hashlib.sha256(path.read_bytes()).hexdigest(),
                      datetime.now(timezone.utc), "UTC")
