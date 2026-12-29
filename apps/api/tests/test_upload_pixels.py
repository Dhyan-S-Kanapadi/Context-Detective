import asyncio
import io
import struct
import zlib

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image

from app.storage import save_upload


def large_header_png(width, height):
    def chunk(kind, data):
        value = kind + data
        return struct.pack(">I",len(data))+value+struct.pack(">I",zlib.crc32(value)&0xffffffff)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",width,height,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(b"\x00\x00\x00\x00"))+chunk(b"IEND",b"")


def test_over_pixel_budget_rejected_before_stored_bytes(tmp_path):
    upload = UploadFile(filename="large.png", file=io.BytesIO(large_header_png(8000,6000)))
    with pytest.warns(Image.DecompressionBombWarning), pytest.raises(HTTPException) as error:
        asyncio.run(save_upload(upload,str(tmp_path)))
    assert error.value.status_code == 413
    assert not list(tmp_path.iterdir())


def test_pillow_bomb_error_also_rejected(tmp_path):
    upload = UploadFile(filename="large.png", file=io.BytesIO(large_header_png(10000,10000)))
    with pytest.raises(HTTPException) as error:
        asyncio.run(save_upload(upload,str(tmp_path)))
    assert error.value.status_code == 413
    assert not list(tmp_path.iterdir())
