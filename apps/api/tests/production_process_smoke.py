"""Explicit isolated loopback smoke: real Uvicorn + worker + PostgreSQL.

This is not a cloud deployment or a model-quality test. It creates two
synthetic records in an empty caller-provided disposable database, retaining
the matching test upload files in a new caller-provided directory. The
caller discards both after inspecting the result. No existing data is deleted.
"""
import argparse
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.engine import make_url

from app.auth import REQUIRED_SCOPE
from app.db import session_factory
from app.models import EmbeddingCache, EvidenceSource, Investigation, Job, UploadedAsset

ISSUER="https://local-smoke-issuer.example.invalid"
AUDIENCE="https://local-smoke-api.example.invalid"
PATH="/api/v1/investigations"
FEATURES=("STORED_RETRIEVAL", "WEB_DISCOVERY", "IMAGE_QUERY",
          "IMAGE_DISCOVERY", "CONTEXT_REPORT", "LOCAL_NLI")


def require_loopback_disposable(url, confirmed):
    parsed=make_url(url)
    if (not confirmed or parsed.get_backend_name()!="postgresql"
            or parsed.host!="127.0.0.1" or parsed.query or not parsed.database
            or not parsed.database.startswith("context_smoke_")):
        raise ValueError("explicit disposable loopback context_smoke_* PostgreSQL database required")


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def wait_until(predicate, process, seconds=20):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        if process.poll() is not None:
            raise RuntimeError("local smoke process exited")
        result=predicate()
        if result:
            return result
        time.sleep(.15)
    raise TimeoutError("local smoke did not reach expected state")


def run(database_url, root, confirmed):
    if not __debug__:
        raise ValueError("smoke assertions must be enabled")
    require_loopback_disposable(database_url, confirmed)
    factory=session_factory(database_url)
    with factory() as session:
        for model in (Investigation, Job, UploadedAsset, EvidenceSource, EmbeddingCache):
            if session.scalar(select(func.count()).select_from(model)):
                raise ValueError("smoke database is not empty")
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=False)
    key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    jwk=json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key())) | {"kid":"smoke"}
    jwks=root/"public-jwks.json"
    jwks.write_text(json.dumps({"keys":[jwk]}))
    # Remove provider credentials and disable all opt-in model/web paths.
    env={name:value for name,value in os.environ.items()
         if name not in ("TAVILY_API_KEY","SERPAPI_API_KEY")}
    env.update({"CONTEXT_DETECTIVE_ENV":"production",
                "CONTEXT_DETECTIVE_LOCAL_AUTH_ENABLED":"false",
                "CONTEXT_DETECTIVE_JWT_ISSUER":ISSUER,
                "CONTEXT_DETECTIVE_JWT_AUDIENCE":AUDIENCE,
                "CONTEXT_DETECTIVE_JWT_JWKS_FILE":str(jwks),
                "CONTEXT_DETECTIVE_UPLOAD_DIRECTORY":str(root/"uploads"),
                "CONTEXT_DETECTIVE_WORKER_POLL_SECONDS":".2",
                "DATABASE_URL":database_url,
                "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
    env.update({"CONTEXT_DETECTIVE_"+name+"_ENABLED":"false" for name in FEATURES})

    def headers(subject):
        now=int(time.time())
        payload={"iss":ISSUER,"aud":AUDIENCE,"sub":subject,"iat":now,"exp":now+300,
                 "jti":uuid.uuid4().hex,"client_id":"local-smoke","scope":REQUIRED_SCOPE}
        token=jwt.encode(payload,key,algorithm="RS256",headers={"kid":"smoke","typ":"at+jwt"})
        return {"Authorization":"Bearer "+token,"Idempotency-Key":"smoke-key"}

    a,b=headers("smoke-user-a"),headers("smoke-user-b")
    stream=io.BytesIO()
    Image.new("RGB",(8,8),"blue").save(stream,format="PNG")
    raw=stream.getvalue()
    api=worker=None
    with (root/"api.log").open("wb") as api_log,(root/"worker.log").open("wb") as worker_log:
        try:
            api=subprocess.Popen([sys.executable,"-m","uvicorn","app.main:app",
                                  "--host","127.0.0.1","--port","0","--no-access-log"],
                                  env=env,stdout=api_log,stderr=subprocess.STDOUT)
            def port():
                # Uvicorn selected the bound ephemeral port, not an assumed port.
                match=re.search(rb"Uvicorn running on http://127\.0\.0\.1:(\d+)",
                                (root/"api.log").read_bytes()[-8192:])
                return int(match.group(1)) if match else None
            address=wait_until(port,api)
            with httpx.Client(base_url=f"http://127.0.0.1:{address}",timeout=5,trust_env=False) as http:
                assert http.get("/health").json()=={"status":"ok"}
                assert http.post(PATH,content=b"malformed",headers={"Content-Type":"multipart/form-data; boundary=x"}).status_code==401
                def create(auth,claim):
                    response=http.post(PATH,headers=auth,data={"claim":claim},
                                       files={"image":("smoke.png",raw,"image/png")})
                    assert response.status_code==202
                    return response.json()["investigation_id"]
                aid=create(a,"Synthetic smoke A")
                bid=create(b,"Synthetic smoke B")
                assert aid!=bid and create(a,"Synthetic smoke A")==aid
                assert http.get(f"{PATH}/{aid}",headers=b).status_code==404
                assert http.get(f"{PATH}/{bid}",headers=a).status_code==404
                worker=subprocess.Popen([sys.executable,"-m","app.run_worker"],env=env,
                                        stdout=worker_log,stderr=subprocess.STDOUT)
                def safe_failed():
                    results=[http.get(f"{PATH}/{item}",headers=auth) for item,auth in ((aid,a),(bid,b))]
                    assert all(result.status_code==200 for result in results)
                    records=[result.json() for result in results]
                    if any(record["status"] not in ("failed","completed") for record in records):
                        return False
                    # Default runner intentionally cannot produce a report.
                    assert all(record["status"]=="failed" and record["report"] is None
                               and record["error"]["code"]=="pipeline_not_implemented" for record in records)
                    return True
                wait_until(safe_failed,worker,30)
                with factory() as session:
                    assets=session.scalars(select(UploadedAsset)).all()
                    jobs=session.scalars(select(Job)).all()
                    assert len(assets)==len(jobs)==2
                    assert all((root/"uploads"/asset.storage_key).read_bytes()==raw for asset in assets)
                    assert all(job.state=="finished" and job.attempt==1 and job.lease_token is None for job in jobs)
                return {"api_health":"ok","unauthorized_request":401,"cross_owner_access":404,
                        "distinct_users":2,"idempotent_replay":True,"durable_jobs_failed_safely":2,
                        "originals_verified":2,"external_providers_enabled":False,
                        "note":"default runner disabled; no verdict or production deployment"}
        finally:
            stop(worker)
            stop(api)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir",required=True)
    parser.add_argument("--confirm-disposable",action="store_true")
    args=parser.parse_args()
    try:
        result=run(os.environ["DATABASE_URL"],args.work_dir,args.confirm_disposable)
    except Exception:
        print("Local process smoke failed; inspect isolated logs and disposable test data",file=sys.stderr)
        return 1
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
