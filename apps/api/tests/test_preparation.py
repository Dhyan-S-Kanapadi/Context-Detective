from datetime import datetime, timezone

from PIL import Image

from app.preparation import prepare_claim


def test_prepare_claim_preserves_original_without_inventing_context(tmp_path) -> None:
    image_path = tmp_path / "image.png"
    Image.new("RGB", (4, 4), "blue").save(image_path)

    result = prepare_claim(
        "  A photo from somewhere   ",
        str(image_path),
        "a" * 64,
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
