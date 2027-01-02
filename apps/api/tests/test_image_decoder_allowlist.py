"""Unsupported formats must not enter Pillow decoder plugins at all."""
import asyncio
import hashlib
import io
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.embeddings import ClipProvider, _image_snapshot
from app.evidence_storage import EvidenceStore
from app.ingestion import _image_details
from app.preparation import ImageIntegrityError, prepare_claim_image
from app.storage import save_upload


def image_bytes(fmt):
    with io.BytesIO() as f:
        with Image.new("RGB", (8, 8), "blue") as image:
            image.save(f, format=fmt)
        return f.getvalue()


@pytest.fixture
def bmp_probe(monkeypatch):
    data = image_bytes("BMP")
    Image.init()
    original, accept = Image.OPEN["BMP"]
    invocations = []

    def audited(*args, **kwargs):
        invocations.append(True)
        return original(*args, **kwargs)

    monkeypatch.setitem(Image.OPEN, "BMP", (audited, accept))
    return data, invocations


def test_upload_rejects_bmp_before_decoder(tmp_path, bmp_probe):
    data, invocations = bmp_probe
    upload = UploadFile(filename="untrusted.png", file=io.BytesIO(data))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(save_upload(upload, str(tmp_path)))
    assert exc.value.status_code == 415
    assert not invocations
    assert not list(tmp_path.iterdir())


def test_worker_rejects_bmp_before_decoder(tmp_path, bmp_probe):
    data, invocations = bmp_probe
    path = tmp_path / "stored"
    path.write_bytes(data)
    with pytest.raises(ImageIntegrityError):
        with prepare_claim_image("claim", str(path), hashlib.sha256(data).hexdigest(),
                                 datetime.now(timezone.utc), "UTC",
                                 expected_byte_size=len(data), expected_media_type="image/png"):
            pytest.fail("unexpected decoded image")
    assert not invocations


def test_manifest_validator_and_metadata_refuse_bmp_before_decoder(tmp_path, bmp_probe):
    data, invocations = bmp_probe
    path = tmp_path / "input.png"
    path.write_bytes(data)
    store = EvidenceStore(str(tmp_path / "store"))
    with pytest.raises(ValueError):
        store.validate_import(Path(path.name), tmp_path, "image")
    with pytest.raises(UnidentifiedImageError):
        _image_details(path)
    assert not invocations


def test_stored_evidence_refuses_bmp_before_decoder(bmp_probe):
    data, invocations = bmp_probe
    store = SimpleNamespace(read=lambda key: data)
    item = SimpleNamespace(record_signature=(None, "original/test", hashlib.sha256(data).hexdigest(),
                                             "image/png", 8, 8, None))
    with pytest.raises(ValueError, match="failed integrity"):
        _image_snapshot(store, item)
    assert not invocations


def test_clip_path_refuses_bmp_before_decoder(tmp_path, bmp_probe):
    data, invocations = bmp_probe
    path = tmp_path / "image.png"
    path.write_bytes(data)
    provider = object.__new__(ClipProvider)
    with pytest.raises(UnidentifiedImageError):
        provider.embed_images([str(path)])
    assert not invocations


@pytest.mark.parametrize(("fmt", "mime"), [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")])
def test_supported_formats_keep_upload_worker_and_manifest_working(tmp_path, fmt, mime):
    data = image_bytes(fmt)
    key, digest, size, media = asyncio.run(save_upload(
        UploadFile(filename="misleading.extension", file=io.BytesIO(data)), str(tmp_path / "uploads")))
    assert (size, media) == (len(data), mime)
    assert (tmp_path / "uploads" / key).read_bytes() == data
    assert digest == hashlib.sha256(data).hexdigest()
    with prepare_claim_image("claim", str(tmp_path / "uploads" / key), digest,
                             datetime.now(timezone.utc), "UTC",
                             expected_byte_size=size, expected_media_type=mime) as (_, image):
        assert image.size == (8, 8)
    path = tmp_path / "input"
    path.write_bytes(data)
    EvidenceStore(str(tmp_path / "store")).validate_import(Path(path.name), tmp_path, "image")
    assert _image_details(path) == (mime, 8, 8)
