import shutil
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from app.local_ocr import (
    LocalTesseract, MAX_OUTPUT_BYTES, MAX_PIXELS, MAX_SIDE, MAX_TEXT_CHARS,
    OcrOutputLimit, OcrTimeout, OcrUnavailable, _preprocess, _run_bounded, normalize_text,
)


def screenshot():
    image=Image.new("RGB",(1200,300),"white")
    draw=ImageDraw.Draw(image)
    font=ImageFont.load_default(size=64)
    draw.text((40,80),"PRIVATE SCREENSHOT TEXT",fill="black",font=font)
    return image


def installed_ocr():
    if not shutil.which("tesseract"):
        pytest.skip("optional Tesseract not installed")
    try:return LocalTesseract()
    except ValueError:pytest.skip("Tesseract 5 English data not installed")


def test_real_synthetic_image_and_blank():
    model=installed_ocr()
    with screenshot() as image:
        result=model.recognize(image)
    assert result.status=="recognized" and result.text=="PRIVATE SCREENSHOT TEXT"
    assert (result.width,result.height)==(1200,300)
    assert len(model.identity.traineddata_sha256)==64
    with Image.new("RGB",(200,200),"white") as blank:
        assert model.recognize(blank).status=="empty"


def test_preprocessing_bounds_and_transparency():
    with Image.new("RGBA",(4000,2000),(0,0,0,0)) as image, _preprocess(image) as raster:
        assert raster.mode=="L" and raster.width*raster.height<=MAX_PIXELS
        assert max(raster.size)<=MAX_SIDE and raster.getpixel((0,0))==255
        assert 1.99 < raster.width/raster.height < 2.01


def test_normalization_bounds_and_no_hidden_controls():
    text,truncated=normalize_text("Hello\u202e\nworld\x00".encode())
    assert text=="Hello world" and not truncated
    text,truncated=normalize_text(b"x "*5000)
    assert truncated and len(text)<=MAX_TEXT_CHARS and len(text.split())<=300
    text,truncated=normalize_text(b"A"*5000)
    assert truncated and len(text)==MAX_TEXT_CHARS
    with pytest.raises(OcrUnavailable):normalize_text(b"\xff")


def test_subprocess_timeout_and_output_limit(tmp_path):
    with pytest.raises(OcrTimeout):
        _run_bounded([sys.executable,"-c","import time;time.sleep(5)"],cwd=str(tmp_path),timeout=.1)
    with pytest.raises(OcrOutputLimit):
        _run_bounded([sys.executable,"-c","print('x'*100000)"],cwd=str(tmp_path),timeout=5,cap=1000)


def test_model_change_fails_closed(tmp_path):
    model=installed_ocr()
    other=tmp_path/"eng.traineddata";other.write_bytes(b"changed")
    model.model_file=other
    with screenshot() as image:
        result=model.recognize(image)
    assert result.status=="unavailable" and not result.text


def test_worker_requires_stored_retrieval_for_local_ocr():
    from app.run_worker import validate_worker_configuration
    with pytest.raises(ValueError,match="OCR requires stored retrieval"):
        validate_worker_configuration({"DATABASE_URL":"configured","CONTEXT_DETECTIVE_LOCAL_OCR_ENABLED":"true"})
    validate_worker_configuration({"DATABASE_URL":"configured","CONTEXT_DETECTIVE_LOCAL_OCR_ENABLED":"true",
        "CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED":"true","CONTEXT_DETECTIVE_UPLOAD_DIRECTORY":"/uploads"})
