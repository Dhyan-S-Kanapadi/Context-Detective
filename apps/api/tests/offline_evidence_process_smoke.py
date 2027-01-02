"""Exercise the new opt-in worker through real processes and a synthetic corpus.

This test is only for a new, empty, explicitly disposable loopback database.
It retains synthetic evidence original bytes, uploads and logs in a new
directory for inspection. It never contacts search or model download APIs.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

import httpx
from PIL import Image, ImageDraw, ImageFont
from sqlalchemy import func, select

from app.db import session_factory
from app.models import EmbeddingCache, EvidenceArtifact, EvidenceSource, Investigation, Job, UploadedAsset
from app.pinned_models import verified_clip_snapshot
from production_process_smoke import require_loopback_disposable, stop, wait_until

PHRASE = "ORBITAL TEST MESSAGE"
CLAIM = "This synthetic screenshot contains a test headline."
URL = "https://example.invalid/offline-process-test"


def run(args):
    if not __debug__:
        raise ValueError("smoke assertions required")
    url = os.environ["DATABASE_URL"]
    require_loopback_disposable(url, args.confirm_disposable)
    factory = session_factory(url)
    with factory() as session:
        for table in (Investigation, Job, UploadedAsset, EvidenceSource, EmbeddingCache):
            if session.scalar(select(func.count()).select_from(table)):
                raise ValueError("database already occupied")
    cache = Path(args.model_cache).resolve(strict=True)
    verified_clip_snapshot(cache)
    nli = Path(args.nli_model).resolve(strict=True)
    root = Path(args.work_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    imports = root / "import"
    imports.mkdir()
    with Image.new("RGB", (1200, 300), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.text((40, 80), PHRASE, font=ImageFont.load_default(size=64), fill="black")
        stream = io.BytesIO()
        image.save(stream, format="PNG")
    raw = stream.getvalue()
    (imports / "image.png").write_bytes(raw)
    (imports / "article.txt").write_text("A synthetic demonstration card is labeled ORBITAL TEST MESSAGE.", encoding="utf-8")
    manifest = {"schema_version": 1, "records": [{
        "source_identity": "offline-synthetic-smoke", "source_url": URL,
        "title": "Synthetic offline process test", "article_path": "article.txt",
        "images": [{"path": "image.png", "caption": PHRASE}],
        "provenance": {"kind": "synthetic-test-only"},
        "license_metadata": {"usage": "test-only"},
    }]}
    (imports / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    # Only local DB, local shared development API and pinned read-only model paths.
    env = {k: v for k, v in os.environ.items()
           if k not in ("TAVILY_API_KEY", "SERPAPI_API_KEY", "CONTEXT_DETECTIVE_JWT_ISSUER",
                        "CONTEXT_DETECTIVE_JWT_AUDIENCE", "CONTEXT_DETECTIVE_JWT_JWKS_FILE")}
    env.update({
        "DATABASE_URL": url, "CONTEXT_DETECTIVE_ENV": "test",
        "CONTEXT_DETECTIVE_LOCAL_AUTH_ENABLED": "true",
        "CONTEXT_DETECTIVE_UPLOAD_DIRECTORY": str(root / "uploads"),
        "CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY": str(root / "evidence"),
        "CONTEXT_DETECTIVE_VERIFIED_CLIP_CACHE": str(cache),
        "CONTEXT_DETECTIVE_NLI_MODEL_DIRECTORY": str(nli),
        "CONTEXT_DETECTIVE_WORKER_POLL_SECONDS": ".2",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "ORT_DISABLE_TELEMETRY": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
    })
    env.update({"CONTEXT_DETECTIVE_" + key + "_ENABLED": "true" for key in (
        "OFFLINE_EVIDENCE", "STORED_RETRIEVAL", "IMAGE_QUERY", "CONTEXT_REPORT", "LOCAL_NLI", "LOCAL_OCR")})
    env.update({"CONTEXT_DETECTIVE_" + key + "_ENABLED": "false" for key in (
        "WEB_DISCOVERY", "IMAGE_DISCOVERY")})
    with (root / "seed.log").open("wb") as seed_log:
        subprocess.run([sys.executable, "-m", "app.ingestion", "--manifest", str(imports / "manifest.json"),
                        "--import-root", str(imports), "--storage-root", str(root / "evidence"),
                        "--visibility", "public"], env=env, stdout=seed_log,
                       stderr=subprocess.STDOUT, timeout=60, check=True)
        subprocess.run([sys.executable, "-m", "app.embed_cli", "--storage-root", str(root / "evidence"),
                        "--visibility", "public", "--source-identity", "offline-synthetic-smoke"],
                       env=env, stdout=seed_log, stderr=subprocess.STDOUT, timeout=180, check=True)
    api = worker = None
    with (root / "api.log").open("wb") as api_log, (root / "worker.log").open("wb") as worker_log:
        try:
            api = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app",
                                    "--host", "127.0.0.1", "--port", "0", "--no-access-log"],
                                   env=env, stdout=api_log, stderr=subprocess.STDOUT)
            def port():
                match = re.search(rb"Uvicorn running on http://127\.0\.0\.1:(\d+)",
                                  (root / "api.log").read_bytes()[-8192:])
                return int(match.group(1)) if match else None
            address = wait_until(port, api)
            worker = subprocess.Popen([sys.executable, "-m", "app.run_worker"], env=env,
                                       stdout=worker_log, stderr=subprocess.STDOUT)
            wait_until(lambda: b"Offline evidence worker ready" in (root / "worker.log").read_bytes(),
                       worker, seconds=150)
            with httpx.Client(base_url=f"http://127.0.0.1:{address}", timeout=5, trust_env=False) as http:
                assert http.get("/health").json() == {"status": "ok"}
                response = http.post("/api/v1/investigations", data={"claim": CLAIM},
                                     files={"image": ("synthetic.png", raw, "image/png")})
                assert response.status_code == 202
                iid = uuid.UUID(response.json()["investigation_id"])
                def completed():
                    current = http.get(f"/api/v1/investigations/{iid}").json()
                    return current if current["status"] in ("completed", "failed") else None
                final = wait_until(completed, worker, seconds=90)
                assert final["status"] == "completed"
                assert final["report"]["verdict"] == "insufficient_evidence"
                assert any(row["source_url"] == URL for row in final["report"]["evidence"])
            with factory() as session:
                artifacts = {a.kind: a.payload for a in session.scalars(select(EvidenceArtifact).where(
                    EvidenceArtifact.investigation_id == iid))}
                asset = session.scalar(select(UploadedAsset).where(UploadedAsset.investigation_id == iid))
                assert asset and (root / "uploads" / asset.storage_key).read_bytes() == raw
                assert artifacts["upload_ocr"]["text"] == PHRASE
                assert artifacts["upload_ocr"]["upload_sha256"] == hashlib.sha256(raw).hexdigest()
                assert artifacts["ocr_retrieval"]["candidates"]
                assert "verification_proposal" in artifacts
                assert not any(key in artifacts for key in ("web_discovery", "image_discovery"))
            return {"status": "completed", "public_verdict": "insufficient_evidence",
                    "ingestion_cli": True, "embedding_cli": True, "actual_separate_worker": True,
                    "local_http_api": True, "verified_original": True, "actual_ocr": True,
                    "actual_clip": True, "actual_nli": True, "external_discovery": False,
                    "scope": "synthetic wiring smoke, not Docker execution or real-world accuracy"}
        finally:
            stop(worker)
            stop(api)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model-cache", "nli-model", "work-dir"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--confirm-disposable", action="store_true")
    try:
        result = run(parser.parse_args())
    except Exception:
        # Synthetic test logs are retained locally for debugging; avoid private paths.
        print("Local evidence process smoke failed; inspect the isolated logs.", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
