"""Bound authenticated multipart request bodies before the form parser.

The separate storage layer still enforces the exact image byte/pixel limits.
This cap includes multipart envelope, headers, and fields. It does not replace
server/proxy connection, request-rate, concurrency, or timeout controls.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from starlette.formparsers import MultiPartException
from starlette.requests import Request
from starlette.responses import JSONResponse

from .storage import MAX_UPLOAD_BYTES

MAX_INVESTIGATION_BODY_BYTES = MAX_UPLOAD_BYTES + 1024 * 1024
_LENGTH = re.compile(r"[0-9]{1,12}", re.ASCII)


def request_limit_response(status: int) -> JSONResponse:
    if status == 413:
        code, message = "request_too_large", "investigation request exceeds 11 MiB"
    else:
        code, message = "invalid_content_length", "invalid request content length"
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def declared_body_status(request: Request) -> int | None:
    values = request.headers.getlist("content-length")
    if not values:
        return None  # streamed or otherwise unknown-length body
    if len(values) != 1 or _LENGTH.fullmatch(values[0]) is None:
        return 400
    if int(values[0]) > MAX_INVESTIGATION_BODY_BYTES:
        return 413
    return None


@dataclass
class BodyBudget:
    received: int = 0
    exceeded: bool = False

    def wrap(self, request: Request) -> Request:
        # Keep the same scope (including verified auth state and routing context),
        # but wrap the ASGI receive channel without buffering the entire body.
        upstream = request.receive

        async def receive():
            message = await upstream()
            if message.get("type") == "http.request":
                self.received += len(message.get("body", b""))
                if self.received > MAX_INVESTIGATION_BODY_BYTES:
                    self.exceeded = True
                    # Starlette's multipart parser closes partial spooled files
                    # on MultiPartException even on older supported releases.
                    # Request.form normally maps this to 400; route wrapper
                    # translates only our marked budget violation to safe 413.
                    raise MultiPartException("investigation body limit exceeded")
            return message

        return Request(request.scope, receive=receive)
