"""Private loopback-only HTTP test for authenticated request admission.

Requires the installed API environment. Creates only a disposable synthetic
development/test process without DB, provider credentials or external access.
"""
from __future__ import annotations
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

CAP = 11 * 1024 * 1024


def main():
    api = Path(__file__).resolve().parents[1] / "apps" / "api"
    with tempfile.TemporaryDirectory(prefix="context-request-limit-") as tmp:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = os.environ.copy()
        env.update(CONTEXT_DETECTIVE_ENV="test", CONTEXT_DETECTIVE_LOCAL_AUTH_ENABLED="true",
                   DATABASE_URL="", CONTEXT_DETECTIVE_UPLOAD_DIRECTORY=str(Path(tmp) / "uploads"))
        for key in ("CONTEXT_DETECTIVE_JWT_ISSUER","CONTEXT_DETECTIVE_JWT_AUDIENCE","CONTEXT_DETECTIVE_JWT_JWKS_FILE"):
            env.pop(key, None)
        with (Path(tmp) / "uvicorn.log").open("wb") as log:
            p = subprocess.Popen([sys.executable,"-m","uvicorn","app.main:app","--host","127.0.0.1",
                                  "--port",str(port),"--log-level","warning"],cwd=api,env=env,stdout=log,stderr=log)
            try:
                for _ in range(80):
                    c = http.client.HTTPConnection("127.0.0.1",port,timeout=1)
                    try:
                        c.request("GET","/health")
                        r=c.getresponse()
                        if r.status == 200:
                            break
                    except (OSError,http.client.HTTPException):
                        time.sleep(.1)
                    finally:
                        c.close()
                else:
                    raise RuntimeError("private HTTP process not ready")
                c = http.client.HTTPConnection("127.0.0.1",port,timeout=10)
                try:
                    c.putrequest("POST","/api/v1/investigations")
                    c.putheader("Content-Type","multipart/form-data; boundary=smokeboundary")
                    c.putheader("Content-Length",str(CAP+1))
                    c.endheaders()
                    # Send no body; response must arrive before consumption.
                    r=c.getresponse()
                    body=json.loads(r.read())
                    assert r.status==413 and body["error"]["code"]=="request_too_large"
                finally:
                    c.close()
                c = http.client.HTTPConnection("127.0.0.1",port,timeout=20)
                try:
                    c.putrequest("POST","/api/v1/investigations")
                    c.putheader("Content-Type","multipart/form-data; boundary=smokeboundary")
                    c.putheader("Transfer-Encoding","chunked")
                    c.endheaders()
                    def chunk(b: bytes):
                        c.send(f"{len(b):X}\r\n".encode());c.send(b);c.send(b"\r\n")
                    chunk(b'--smokeboundary\r\nContent-Disposition: form-data; name="claim"\r\n\r\nsynthetic\r\n--smokeboundary\r\nContent-Disposition: form-data; name="image"; filename="test.png"\r\nContent-Type: image/png\r\n\r\n')
                    for _ in range(11):
                        chunk(b"x"*(1024*1024))
                    # Do not send zero-size terminating chunk; actual response
                    # must arrive while request is still incomplete.
                    r=c.getresponse()
                    body=json.loads(r.read())
                    assert r.status==413 and body["error"]["code"]=="request_too_large"
                finally:
                    c.close()
                assert not (Path(tmp)/"uploads").exists()
            finally:
                p.terminate()
                p.wait(timeout=15)
        print(json.dumps({"declared_oversize_without_body":413,"chunked_overflow_before_terminal_chunk":413,
                          "upload_root_created":False,"private_process_stopped":True}))

if __name__ == "__main__":
    main()
