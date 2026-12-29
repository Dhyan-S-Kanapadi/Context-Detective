from __future__ import annotations

import os
import base64
import hashlib
import logging
import uuid
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, UploadFile
from pydantic import BaseModel
from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from .auth import AuthenticationRequired, AuthenticatedRoute, JwtAuthenticator, authenticated_owner
from .db import runtime_session_factory as session_factory
from .models import IdempotencyRecord, Investigation, Job, UploadedAsset
from .storage import delete_upload, save_upload

LOGGER = logging.getLogger(__name__)
LOCAL_ENVIRONMENTS = frozenset({"development", "test"})


def _lookup_idempotency(session, owner: str, key: str):
    return session.execute(select(IdempotencyRecord).where(
        IdempotencyRecord.owner_scope == owner, IdempotencyRecord.key == key
    )).scalar_one_or_none()


def _is_idempotency_race(exc: Exception) -> bool:
    return (isinstance(exc, IntegrityError)
            and getattr(getattr(exc.orig, "diag", None), "constraint_name", None)
            == "uq_idempotency_owner_key")


def _rollback(session) -> bool:
    try:
        session.rollback()
        return True
    except Exception:
        # A failed rollback cannot establish that persisted bytes are unreferenced.
        LOGGER.warning("investigation rollback failed; retaining upload")
        return False


def _discard_upload(directory: str, key: str) -> None:
    try:
        delete_upload(directory, key)
    except OSError:
        LOGGER.warning("upload cleanup failed; retain for reconciliation: %s", key)


class PersistenceUnavailable(Exception):
    pass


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
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    jwt_jwks_file: str | None = None

    def __post_init__(self):
        if self.local_auth_enabled and self.environment not in LOCAL_ENVIRONMENTS:
            raise ValueError("shared local authentication requires explicit development or test environment")
        jwt_values = (self.jwt_issuer, self.jwt_audience, self.jwt_jwks_file)
        if any(value is not None for value in jwt_values):
            if self.local_auth_enabled or not all(jwt_values):
                raise ValueError("JWT authentication requires complete configuration and no local bypass")

    @classmethod
    def from_environment(cls) -> "Settings":
        return cls(
            environment=os.getenv("CONTEXT_DETECTIVE_ENV", "unconfigured"),
            host=os.getenv("CONTEXT_DETECTIVE_HOST", "127.0.0.1"),
            port=int(os.getenv("CONTEXT_DETECTIVE_PORT", "8000")),
            database_url=os.getenv("DATABASE_URL", ""),
            local_auth_enabled=os.getenv("CONTEXT_DETECTIVE_LOCAL_AUTH_ENABLED", "false").lower() == "true",
            upload_directory=os.getenv("CONTEXT_DETECTIVE_UPLOAD_DIRECTORY", "./runtime/uploads"),
            jwt_issuer=os.getenv("CONTEXT_DETECTIVE_JWT_ISSUER"),
            jwt_audience=os.getenv("CONTEXT_DETECTIVE_JWT_AUDIENCE"),
            jwt_jwks_file=os.getenv("CONTEXT_DETECTIVE_JWT_JWKS_FILE"),
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    # Construct one engine lazily, only after authentication. A real ASGI
    # lifespan owns it; the lock also covers concurrent first-use requests.
    factory = None
    factory_lock = threading.Lock()
    active_lifespans = 0

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal factory, active_lifespans
        with factory_lock:
            active_lifespans += 1
        try:
            yield
        finally:
            retired = None
            with factory_lock:
                active_lifespans -= 1
                if active_lifespans == 0:
                    retired, factory = factory, None
            if retired is not None:
                await run_in_threadpool(retired.kw["bind"].dispose)

    app = FastAPI(title="Context Detective API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings or Settings.from_environment()

    config = app.state.settings
    app.state.jwt_authenticator = (
        JwtAuthenticator(config.jwt_issuer, config.jwt_audience, config.jwt_jwks_file)
        if config.jwt_issuer is not None else None
    )
    protected = APIRouter(route_class=AuthenticatedRoute)

    def db_session():
        nonlocal factory
        if not app.state.settings.database_url:
            raise PersistenceUnavailable
        with factory_lock:
            if factory is None:
                try:
                    factory = session_factory(app.state.settings.database_url)
                except (SQLAlchemyError, ValueError, ImportError):
                    # Invalid operator configuration may include credentials.
                    raise PersistenceUnavailable from None
            current_factory = factory
        session = current_factory()
        try:
            yield session
        finally:
            session.close()

    def error(status: int, code: str, message: str):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})

    @app.exception_handler(AuthenticationRequired)
    async def authentication_required(_request, _exc):
        response = error(401, "authentication_required", "authentication is required")
        response.headers["WWW-Authenticate"] = "Bearer"
        return response

    @app.exception_handler(PersistenceUnavailable)
    @app.exception_handler(SQLAlchemyError)
    async def persistence_unavailable(_request, _exc):
        LOGGER.warning("database operation unavailable")
        return error(503, "persistence_unavailable", "investigation data is temporarily unavailable")

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @protected.post("/api/v1/investigations", status_code=202)
    async def create_investigation(
        claim: str = Form(...), image: UploadFile = File(...), timezone_name: str = Form("UTC", alias="timezone"),
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"), owner: str = Depends(authenticated_owner), session=Depends(db_session),
    ):
        claim = claim.strip()
        if not claim or len(claim) > 2000:
            return error(422, "invalid_claim", "claim must contain 1 to 2000 non-whitespace characters")
        try: ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError: return error(422, "invalid_timezone", "timezone must be an IANA timezone")
        if idempotency_key is not None and (not idempotency_key.strip() or len(idempotency_key) > 255):
            return error(400, "invalid_idempotency_key", "Idempotency-Key must contain 1 to 255 characters")
        directory = app.state.settings.upload_directory
        key, sha, size, media = await save_upload(image, directory)
        # Keep checkout waits, synchronous PostgreSQL calls and file
        # compensation off the async event loop. The request still owns its
        # individual session; it is never used concurrently.
        def persist():
            fingerprint = hashlib.sha256(f"{claim}\0{timezone_name}\0{sha}".encode()).hexdigest()

            def replay(existing):
                if existing.fingerprint != fingerprint:
                    return error(409, "idempotency_conflict", "idempotency key was used for another request")
                return {"investigation_id": str(existing.investigation_id), "status": "queued"}

            def unavailable():
                return error(503, "persistence_unavailable", "investigation could not be queued")

            try:
                if idempotency_key is not None:
                    existing = _lookup_idempotency(session, owner, idempotency_key)
                    if existing is not None:
                        _discard_upload(directory, key)
                        return replay(existing)
                investigation = Investigation(owner_scope=owner, claim=claim, timezone=timezone_name)
                session.add(investigation)
                session.flush()
                investigation_id = investigation.id
                session.add(UploadedAsset(investigation_id=investigation_id, storage_key=key,
                                          sha256=sha, byte_size=size, media_type=media))
                session.add(Job(investigation_id=investigation_id))
                if idempotency_key is not None:
                    session.add(IdempotencyRecord(owner_scope=owner, key=idempotency_key,
                                                  fingerprint=fingerprint, investigation_id=investigation_id))
                # Complete all writes and uniqueness checks before COMMIT. The unique
                # owner/key constraint serializes competing inserts across processes.
                session.flush()
            except Exception as exc:
                if not _rollback(session):
                    LOGGER.warning("upload retained after uncertain rollback: %s", key)
                    return unavailable()
                _discard_upload(directory, key)
                if idempotency_key is not None and _is_idempotency_race(exc):
                    try:
                        winner = _lookup_idempotency(session, owner, idempotency_key)
                        if winner is not None:
                            return replay(winner)
                    except Exception:
                        _rollback(session)
                return unavailable()

            try:
                session.commit()
            except Exception:
                # A connection loss can occur after PostgreSQL committed. Do not
                # delete or move the referenced file even if a rollback succeeds.
                _rollback(session)
                LOGGER.warning("upload retained after uncertain commit: %s", key)
                return unavailable()
            return {"investigation_id": str(investigation_id), "status": "queued"}

        return await run_in_threadpool(persist)

    def public(item: Investigation):
        def stamp(value): return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        return {"investigation_id": str(item.id), "claim": item.claim, "status": item.status, "stage": item.stage, "created_at": stamp(item.created_at), "updated_at": stamp(item.updated_at)}

    @protected.get("/api/v1/investigations/{investigation_id}")
    def get_investigation(investigation_id: uuid.UUID, owner: str = Depends(authenticated_owner), session=Depends(db_session)):
        item = session.execute(select(Investigation).where(Investigation.id == investigation_id, Investigation.owner_scope == owner)).scalar_one_or_none()
        if not item: return error(404, "not_found", "investigation was not found")
        return public(item) | {"report": item.report, "error": item.error}

    @protected.get("/api/v1/investigations")
    def list_investigations(limit: int = 20, cursor: str | None = None, owner: str = Depends(authenticated_owner), session=Depends(db_session)):
        if not 1 <= limit <= 100: return error(422, "invalid_limit", "limit must be between 1 and 100")
        query = select(Investigation).where(Investigation.owner_scope == owner).order_by(desc(Investigation.created_at), desc(Investigation.id))
        if cursor:
            try: offset = int(base64.urlsafe_b64decode(cursor.encode()).decode())
            except Exception: return error(400, "invalid_cursor", "cursor is invalid")
        else: offset = 0
        items = session.execute(query.offset(offset).limit(limit + 1)).scalars().all()
        next_cursor = base64.urlsafe_b64encode(str(offset + limit).encode()).decode() if len(items) > limit else None
        return {"items": [public(item) for item in items[:limit]], "next_cursor": next_cursor}

    app.include_router(protected)
    return app


app = create_app()
