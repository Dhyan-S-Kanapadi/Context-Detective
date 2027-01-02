"""Exercise real FastAPI multipart parser and streamed ASGI request channel."""
from __future__ import annotations

import asyncio
import io

import httpx
import pytest
from PIL import Image
from starlette import formparsers
from fastapi.testclient import TestClient

import app.main as api
from app.request_limits import MAX_INVESTIGATION_BODY_BYTES
from app.storage import MAX_UPLOAD_BYTES

PATH = "/api/v1/investigations"
BOUNDARY = "context-limits-test"
HEAD = {"content-type": f"multipart/form-data; boundary={BOUNDARY}"}
PREFIX = (f"--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"claim\"\r\n\r\n"
          f"synthetic size check\r\n--{BOUNDARY}\r\n"
          "Content-Disposition: form-data; name=\"image\"; filename=\"test.png\"\r\n"
          "Content-Type: image/png\r\n\r\n").encode()
SUFFIX = f"\r\n--{BOUNDARY}--\r\n".encode()


def make_app(tmp_path, auth=True):
    return api.create_app(api.Settings("test", "127.0.0.1", 8000, "", auth, str(tmp_path / "uploads")))


def assert_no_upload(tmp_path):
    assert not (tmp_path / "uploads").exists()


def test_declared_oversize_rejected_before_read_or_db(tmp_path, monkeypatch):
    consumed, = [0]
    async def stream():
        nonlocal consumed
        consumed += 1
        raise AssertionError("body should not be read")
        yield b""
    async def go():
        headers = HEAD | {"content-length": str(MAX_INVESTIGATION_BODY_BYTES + 1)}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app(tmp_path)), base_url="http://test") as client:
            return await client.post(PATH, headers=headers, content=stream())
    response = asyncio.run(go())
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert consumed == 0
    assert_no_upload(tmp_path)


def test_unauthenticated_oversize_keeps_auth_precedence(tmp_path):
    seen = []
    async def stream():
        seen.append(True)
        raise AssertionError("unauthenticated stream should not be read")
        yield b""
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app(tmp_path,False)),base_url="http://test") as client:
            return await client.post(PATH,headers=HEAD | {"content-length":str(MAX_INVESTIGATION_BODY_BYTES+1)},content=stream())
    r=asyncio.run(go())
    assert r.status_code==401 and r.json()["error"]["code"]=="authentication_required"
    assert not seen
    assert_no_upload(tmp_path)


@pytest.mark.parametrize("headers", [
    [("content-length","-1")],
    [("content-length","banana")],
    [("content-length","12"),("content-length","12")],
    [("content-length","9"*100)],
])
def test_malformed_length_returns_bounded_safe_error(tmp_path,headers):
    with TestClient(make_app(tmp_path)) as client:
        r=client.post(PATH,headers=headers+list(HEAD.items()),content=b"")
    assert r.status_code==400 and r.json()["error"]["code"]=="invalid_content_length"
    assert_no_upload(tmp_path)


@pytest.mark.parametrize("declared", [None, "1"])
def test_stream_overflow_stops_consumption_and_closes_spools(tmp_path,monkeypatch,declared):
    handles=[]; seen=[]
    original=formparsers.SpooledTemporaryFile
    def tracked(*args,**kwargs):
        f=original(*args,**kwargs);handles.append(f);return f
    monkeypatch.setattr(formparsers,"SpooledTemporaryFile",tracked)
    async def stream():
        seen.append(len(PREFIX));yield PREFIX
        for i in range(20):
            seen.append(1024*1024);yield b"x"*(1024*1024)
        raise AssertionError("overflow must stop consumption")
        yield SUFFIX
    async def go():
        headers=dict(HEAD)
        if declared is not None:headers["content-length"]=declared
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app(tmp_path)),base_url="http://test") as client:
            return await client.post(PATH,headers=headers,content=stream())
    response=asyncio.run(go())
    assert response.status_code==413
    assert response.json()["error"]["code"]=="request_too_large"
    assert len(seen)<20
    assert sum(seen)>MAX_INVESTIGATION_BODY_BYTES
    assert sum(seen[:-1])<=MAX_INVESTIGATION_BODY_BYTES
    # Parser actually created a spooled upload before the later overflow.
    assert handles and all(f.closed for f in handles)
    assert_no_upload(tmp_path)


def test_exact_envelope_limit_passes_body_guard(tmp_path):
    body=PREFIX+b'x'*(MAX_INVESTIGATION_BODY_BYTES-len(PREFIX)-len(SUFFIX))+SUFFIX
    assert len(body)==MAX_INVESTIGATION_BODY_BYTES
    with TestClient(make_app(tmp_path)) as client:
        r=client.post(PATH,headers=HEAD,content=body)
    # The envelope is allowed; intentionally missing DB prevents persistence.
    # The independent image-size limit still applies with a configured database.
    assert r.status_code==503
    assert_no_upload(tmp_path)


def test_legal_max_image_with_multipart_envelope_passes_body_guard(tmp_path):
    stream=io.BytesIO();Image.new("RGB",(1,1),"blue").save(stream,format="PNG")
    raw=stream.getvalue()+b"x"*(MAX_UPLOAD_BYTES-len(stream.getvalue()))
    assert len(raw)==MAX_UPLOAD_BYTES
    with TestClient(make_app(tmp_path)) as client:
        r=client.post(PATH,data={"claim":"界"*2000,"timezone":"UTC"},files={"image":("valid.png",raw,"image/png")})
    assert r.status_code==503
    assert_no_upload(tmp_path)


def test_chunked_small_multipart_reaches_existing_db_boundary(tmp_path):
    async def stream():
        yield PREFIX
        yield b"small synthetic file"
        yield SUFFIX
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app(tmp_path)),base_url="http://test") as client:
            return await client.post(PATH,headers=HEAD,content=stream())
    assert asyncio.run(go()).status_code==503
    assert_no_upload(tmp_path)
