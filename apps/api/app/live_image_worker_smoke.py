"""Explicit, isolated live-provider smoke for the authorized worker image path."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image
from sqlalchemy import delete, select
from sqlalchemy.exc import DBAPIError

from .db import session_factory
from .embeddings import ClipProvider
from .evidence_repository import UncertainCommitError
from .evidence_storage import EvidenceStore, MAX_BYTES
from .image_discovery import SerpApiLens
from .image_search_authorization import authorize_public_image, validate_public_image_url
from .models import EvidenceArtifact, EvidenceSource, Investigation, Job, UploadedAsset
from .run_worker import build_public_image_discovery
from .worker import DefaultRunner


class SmokeCleanupRequired(RuntimeError):
    def __init__(self, owner, directory):
        self.owner, self.directory = owner, directory
        super().__init__("smoke cleanup requires reconciliation")


def execute_smoke(factory, provider, image_provider, image_bytes, media_type, public_image_url):
    """Exercise a runner with a synthetic job; delete only this operation's rows."""
    owner = uuid.uuid4().hex
    investigation_id = None
    digest = hashlib.sha256(image_bytes).hexdigest()
    root = Path(tempfile.mkdtemp(prefix="context-detective-live-smoke-"))
    uncertain = False
    try:
        (root / "upload").write_bytes(image_bytes)
        store = EvidenceStore(str(root / "evidence"))
        try:
            with factory.begin() as session:
                investigation = Investigation(owner_scope=owner, claim="synthetic image discovery smoke", timezone="UTC", status="queued")
                session.add(investigation); session.flush(); investigation_id = investigation.id
                session.add(Job(investigation_id=investigation_id, state="queued", attempt=0))
                session.add(UploadedAsset(investigation_id=investigation_id, storage_key="upload", sha256=digest, media_type=media_type, byte_size=len(image_bytes)))
            authorize_public_image(factory, investigation_id, owner, public_image_url)
            with factory.begin() as session:
                job = session.get(Job, investigation_id)
                job.state = "running"; job.attempt = 1; job.lease_token = owner
                job.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=10)
            callback = build_public_image_discovery(factory, store, image_provider)
            report, error = DefaultRunner(factory, provider, str(root), evidence_store=store,
                                          use_image_query=True, image_discovery=callback).run(investigation_id, owner)
            if report is not None or not error or error.get("code") != "pipeline_not_implemented":
                raise RuntimeError("unexpected runner outcome")
            with factory() as session:
                outcome = session.execute(select(EvidenceArtifact).where(EvidenceArtifact.investigation_id == investigation_id, EvidenceArtifact.kind == "image_discovery")).scalar_one_or_none()
                if not outcome or outcome.payload.get("status") == "provider_unavailable":
                    raise RuntimeError("provider did not complete")
                result = {"provider_request_completed": True, "accepted": outcome.payload["accepted"],
                          "rejected": outcome.payload["rejected"], "unchanged": outcome.payload["unchanged"],
                          "budget_exhausted": outcome.payload["budget_exhausted"], "verdict": None}
            return result
        except (UncertainCommitError, DBAPIError):
            uncertain = True
            raise SmokeCleanupRequired(owner, root) from None
        finally:
            if not uncertain:
                try:
                    with factory.begin() as session:
                        if investigation_id is not None:
                            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
                        session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == owner))
                except Exception:
                    uncertain = True
                    raise SmokeCleanupRequired(owner, root) from None
    finally:
        if not uncertain:
            shutil.rmtree(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one potentially billable public-image worker smoke using a disposable database.")
    parser.add_argument("--image-root", required=True, help="Trusted local root containing the synthetic image")
    parser.add_argument("--image-path", required=True, help="Relative path of the synthetic image within the root")
    parser.add_argument("--public-image-url", required=True, help="Already-public URL of that same image")
    parser.add_argument("--model-cache", required=True, help="Existing local pinned CLIP cache")
    parser.add_argument("--confirm-image-matches-url", action="store_true")
    parser.add_argument("--confirm-disposable-database", action="store_true")
    parser.add_argument("--confirm-external-request", action="store_true")
    args = parser.parse_args(argv)
    if not (args.confirm_image_matches_url and args.confirm_disposable_database and args.confirm_external_request):
        parser.error("all three confirmation flags are required")
    missing = [name for name in ("POSTGRES_TEST_DATABASE_URL", "SERPAPI_API_KEY") if not os.getenv(name, "").strip()]
    if missing:
        print("missing configuration: " + ", ".join(missing), file=sys.stderr)
        return 2
    try:
        validate_public_image_url(args.public_image_url)
        root = Path(args.image_root).resolve(strict=True)
        relative = Path(args.image_path)
        EvidenceStore(str(root), create=False).validate_import(relative, root, "image")
        with (root / relative).resolve(strict=True).open("rb") as source:
            image_bytes = source.read(MAX_BYTES + 1)
        if len(image_bytes) > MAX_BYTES:
            raise ValueError("image exceeds size limit")
        from io import BytesIO
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"} or image.width * image.height > 40_000_000:
                raise ValueError("unsupported or excessive image")
            media_type = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[image.format]
            image.load()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        provider = ClipProvider(cache_folder=args.model_cache)
        factory = session_factory(os.environ["POSTGRES_TEST_DATABASE_URL"])
        try:
            result = execute_smoke(factory, provider, SerpApiLens(os.environ["SERPAPI_API_KEY"]), image_bytes, media_type, args.public_image_url)
        finally:
            factory.kw["bind"].dispose()
        print(json.dumps(result))
        return 0
    except SmokeCleanupRequired as exc:
        print(f"smoke cleanup requires reconciliation; owner={exc.owner}; directory={exc.directory}", file=sys.stderr)
        return 1
    except Exception:
        print("live worker smoke failed; check the isolated database, cached model, image and provider settings", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
