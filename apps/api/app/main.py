from __future__ import annotations

import os
import base64
import hashlib
import uuid
from dataclasses import dataclass
from datetime import timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import desc, select

from .db import session_factory
from .models import IdempotencyRecord, Investigation, Job, UploadedAsset
from .storage import delete_upload, save_upload


class HealthResponse(BaseModel):
    status: str


@dataclass(frozen=True)
class Settings:
    environment: str
    host: str
    port: int
    database_url: str
    local_auth_enabled: bool
    upload_directory: str

    @classmethod
    def from_environment(cls) -> "Settings":
        return cls(
            environment=os.getenv("CONTEXT_DETECTIVE_ENV", "development"),
            host=os.getenv("CONTEXT_DETECTIVE_HOST", "127.0.0.1"),
            port=int(os.getenv("CONTEXT_DETECTIVE_PORT", "8000")),
            database_url=os.getenv("DATABASE_URL", ""),
            local_auth_enabled=os.getenv("CONTEXT_DETECTIVE_LOCAL_AUTH_ENABLED", "false").lower() == "true",
            upload_directory=os.getenv("CONTEXT_DETECTIVE_UPLOAD_DIRECTORY", "./runtime/uploads"),
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Context Detective API", version="0.1.0")
    app.state.settings = settings or Settings.from_environment()

    def owner_scope() -> str:
        if not app.state.settings.local_auth_enabled:
            raise HTTPException(401, detail="authentication is required")
        return "local-development-user"

    def db_session():
        if not app.state.settings.database_url:
            raise HTTPException(503, detail="database is not configured")
        session = session_factory(app.state.settings.database_url)()
        try:
            yield session
        finally:
            session.close()

    def error(status: int, code: str, message: str):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post("/api/v1/investigations", status_code=202)
    async def create_investigation(
        claim: str = Form(...), image: UploadFile = File(...), timezone_name: str = Form("UTC", alias="timezone"),
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"), owner: str = Depends(owner_scope), session=Depends(db_session),
    ):
        claim = claim.strip()
        if not claim or len(claim) > 2000:
            return error(422, "invalid_claim", "claim must contain 1 to 2000 non-whitespace characters")
        try: ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError: return error(422, "invalid_timezone", "timezone must be an IANA timezone")
        key, sha, size, media = await save_upload(image, app.state.settings.upload_directory)
        fingerprint = hashlib.sha256(f"{claim}\0{timezone_name}\0{sha}".encode()).hexdigest()
        try:
            if idempotency_key:
                existing = session.execute(select(IdempotencyRecord).where(IdempotencyRecord.owner_scope == owner, IdempotencyRecord.key == idempotency_key)).scalar_one_or_none()
                if existing:
                    delete_upload(app.state.settings.upload_directory, key)
                    if existing.fingerprint != fingerprint: return error(409, "idempotency_conflict", "idempotency key was used for another request")
                    return {"investigation_id": str(existing.investigation_id), "status": "queued"}
            investigation = Investigation(owner_scope=owner, claim=claim, timezone=timezone_name)
            session.add(investigation); session.flush()
            session.add(UploadedAsset(investigation_id=investigation.id, storage_key=key, sha256=sha, byte_size=size, media_type=media))
            session.add(Job(investigation_id=investigation.id))
            if idempotency_key: session.add(IdempotencyRecord(owner_scope=owner, key=idempotency_key, fingerprint=fingerprint, investigation_id=investigation.id))
            session.commit()
            return {"investigation_id": str(investigation.id), "status": "queued"}
        except Exception:
            session.rollback(); delete_upload(app.state.settings.upload_directory, key)
            return error(503, "persistence_unavailable", "investigation could not be queued")

    def public(item: Investigation):
        def stamp(value): return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        return {"investigation_id": str(item.id), "claim": item.claim, "status": item.status, "stage": item.stage, "created_at": stamp(item.created_at), "updated_at": stamp(item.updated_at)}

    @app.get("/api/v1/investigations/{investigation_id}")
    def get_investigation(investigation_id: uuid.UUID, owner: str = Depends(owner_scope), session=Depends(db_session)):
        item = session.execute(select(Investigation).where(Investigation.id == investigation_id, Investigation.owner_scope == owner)).scalar_one_or_none()
        if not item: return error(404, "not_found", "investigation was not found")
        return public(item) | {"report": item.report, "error": item.error}

    @app.get("/api/v1/investigations")
    def list_investigations(limit: int = 20, cursor: str | None = None, owner: str = Depends(owner_scope), session=Depends(db_session)):
        if not 1 <= limit <= 100: return error(422, "invalid_limit", "limit must be between 1 and 100")
        query = select(Investigation).where(Investigation.owner_scope == owner).order_by(desc(Investigation.created_at), desc(Investigation.id))
        if cursor:
            try: offset = int(base64.urlsafe_b64decode(cursor.encode()).decode())
            except Exception: return error(400, "invalid_cursor", "cursor is invalid")
        else: offset = 0
        items = session.execute(query.offset(offset).limit(limit + 1)).scalars().all()
        next_cursor = base64.urlsafe_b64encode(str(offset + limit).encode()).decode() if len(items) > limit else None
        return {"items": [public(item) for item in items[:limit]], "next_cursor": next_cursor}

    return app


app = create_app()
