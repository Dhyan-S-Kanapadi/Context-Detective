from __future__ import annotations

import os
from dataclasses import dataclass

from fastapi import FastAPI
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


@dataclass(frozen=True)
class Settings:
    environment: str
    host: str
    port: int

    @classmethod
    def from_environment(cls) -> "Settings":
        return cls(
            environment=os.getenv("CONTEXT_DETECTIVE_ENV", "development"),
            host=os.getenv("CONTEXT_DETECTIVE_HOST", "127.0.0.1"),
            port=int(os.getenv("CONTEXT_DETECTIVE_PORT", "8000")),
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Context Detective API", version="0.1.0")
    app.state.settings = settings or Settings.from_environment()

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    return app


app = create_app()
