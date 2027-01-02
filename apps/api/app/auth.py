"""Local trust configuration for signed, user-delegated API access tokens.

No discovery, network calls, token issuance, or token-controlled key sources.
The operator must obtain trusted public keys separately and configure the
issuer to issue the dedicated audience and scope only to authenticated users.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from urllib.parse import urlsplit

import jwt
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from fastapi import Request
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException

from .request_limits import BodyBudget, declared_body_status, request_limit_response

ALGORITHM = "RS256"
REQUIRED_SCOPE = "context-detective:investigate"
MAX_TOKEN_BYTES = 8192
MAX_JWKS_BYTES = 65536
MAX_KEYS = 16
MAX_LIFETIME_SECONDS = 3600
LOCAL_OWNER = "local-development-user"
_KID = re.compile(r"[A-Za-z0-9_.-]{1,128}", re.ASCII)
_SEGMENT = re.compile(r"[A-Za-z0-9_-]+", re.ASCII)
_BASE64_SIZE = re.compile(r"[A-Za-z0-9_-]{1,1024}", re.ASCII)


class AuthenticationRequired(Exception):
    """Deliberately does not carry credentials or underlying library errors."""


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON member")
        value[key] = item
    return value


def _reject_constant(_):
    raise ValueError("nonstandard numerical constant")


def _strict_object(raw: bytes) -> dict:
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                       parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    return value


def _token_object(segment: str) -> dict:
    return _strict_object(base64.b64decode(segment + "=" * (-len(segment) % 4),
                                           altchars=b"-_", validate=True))


def _clean_text(value, bound: int) -> bool:
    # Keep exact identifiers; no normalization or case-folding.
    return (isinstance(value, str) and bool(value) and value == value.strip()
            and len(value.encode("utf-8")) <= bound
            and not any(ord(c) < 32 or ord(c) == 127 for c in value))


def _issuer_valid(issuer):
    if not _clean_text(issuer, 1024):
        return False
    parsed = urlsplit(issuer)
    # Access the port to reject malformed/out-of-range values.
    _ = parsed.port
    return (parsed.scheme == "https" and bool(parsed.hostname) and
            parsed.username is None and parsed.password is None
            and not parsed.query and not parsed.fragment
            and not any(c.isspace() for c in issuer) and "\\" not in issuer)


def _load_keys(path: str):
    with Path(path).open("rb") as source:
        raw = source.read(MAX_JWKS_BYTES + 1)
    if len(raw) > MAX_JWKS_BYTES:
        raise ValueError("JWKS too large")
    data = _strict_object(raw)
    keys = data.get("keys")
    if set(data) != {"keys"} or not isinstance(keys, list) or not 1 <= len(keys) <= MAX_KEYS:
        raise ValueError("invalid JWKS")
    trusted = {}
    required = {"kty", "kid", "n", "e"}
    allowed = required | {"alg", "use", "key_ops"}
    for item in keys:
        if not isinstance(item, dict) or not required <= set(item) <= allowed:
            raise ValueError("expected public RSA verification JWK")
        kid = item["kid"]
        if (not isinstance(kid, str) or not _KID.fullmatch(kid) or kid in trusted
                or item["kty"] != "RSA" or item.get("alg", ALGORITHM) != ALGORITHM
                or item.get("use", "sig") != "sig"
                or item.get("key_ops", ["verify"]) != ["verify"]):
            raise ValueError("invalid or duplicate public verification key")
        if any(not isinstance(item[name], str) or not _BASE64_SIZE.fullmatch(item[name])
               for name in ("n", "e")):
            raise ValueError("invalid RSA public parameters")
        key = jwt.PyJWK.from_dict(item, algorithm=ALGORITHM).key
        if (not isinstance(key, RSAPublicKey) or not 2048 <= key.key_size <= 4096
                or key.public_numbers().e != 65537):
            raise ValueError("unsupported RSA public key")
        trusted[kid] = key
    return MappingProxyType(trusted)


class JwtAuthenticator:
    def __init__(self, issuer: str, audience: str, jwks_file: str):
        try:
            if not _issuer_valid(issuer) or not _clean_text(audience, 1024) or not jwks_file:
                raise ValueError("invalid issuer, audience or key path")
            self.issuer = issuer
            self.audience = audience
            self.keys = _load_keys(jwks_file)
        except Exception:
            # Configuration failures are fatal at startup, but no local path or
            # key data (including accidentally supplied private parameters) leaks.
            raise ValueError("invalid trusted JWT authentication configuration") from None

    def owner(self, request: Request) -> str:
        try:
            headers = request.headers.getlist("authorization")
            if len(headers) != 1:
                raise ValueError("expected exactly one authorization header")
            header = headers[0]
            if len(header) > MAX_TOKEN_BYTES + 7:
                raise ValueError("authorization too long")
            scheme, separator, token = header.partition(" ")
            if scheme.lower() != "bearer" or not separator or len(token) > MAX_TOKEN_BYTES:
                raise ValueError("expected bounded bearer token")
            segments = token.split(".")
            if len(segments) != 3 or not all(_SEGMENT.fullmatch(s) for s in segments):
                raise ValueError("invalid compact JWT")
            # These unverified objects are used solely for strict structure/key
            # selection. Identity is used only after jwt.decode verifies them.
            jose = _token_object(segments[0])
            claims = _token_object(segments[1])
            kid = jose.get("kid")
            if (set(jose) != {"alg", "typ", "kid"} or jose["alg"] != ALGORITHM
                    or jose["typ"] not in ("at+jwt", "application/at+jwt")
                    or not isinstance(kid, str) or kid not in self.keys):
                raise ValueError("unsupported token type or key")
            required = ("iss", "aud", "sub", "exp", "iat", "jti", "client_id", "scope")
            if not all(name in claims for name in required):
                raise ValueError("missing access-token claim")
            # PyJWT accepts some strings/floats as NumericDate. Our explicit,
            # bounded profile avoids coercion and excessive lifetimes.
            for name in ("iat", "exp", "nbf"):
                if name in claims and (type(claims[name]) is not int or not 0 <= claims[name] <= 253402300799):
                    raise ValueError("invalid NumericDate")
            if (not 0 < claims["exp"] - claims["iat"] <= MAX_LIFETIME_SECONDS
                    or ("nbf" in claims and claims["nbf"] >= claims["exp"])):
                raise ValueError("invalid token lifetime")
            verified = jwt.decode(token, self.keys[kid], algorithms=[ALGORITHM],
                                  issuer=self.issuer, audience=self.audience,
                                  options={"require": list(required)})
            # Single-resource tokens only; an array with exactly one audience
            # is allowed by JWT. Reject other-resource or multi-resource tokens.
            if verified["iss"] != self.issuer or verified["aud"] not in (self.audience, [self.audience]):
                raise ValueError("unexpected API audience")
            if not all(_clean_text(verified[k], 1024) for k in ("sub", "jti", "client_id", "scope")):
                raise ValueError("invalid access-token identity or scope")
            if REQUIRED_SCOPE not in verified["scope"].split(" "):
                raise ValueError("required scope missing")
            # Length-delimited encoding avoids delimiter collisions. The JWT
            # namespace is disjoint from the local development owner.
            identity = json.dumps([verified["iss"], verified["sub"]],
                                  ensure_ascii=True, separators=(",", ":")).encode("ascii")
            return "jwt-v1:" + hashlib.sha256(identity).hexdigest()
        except Exception:
            raise AuthenticationRequired() from None


class AuthenticatedRoute(APIRoute):
    """Authenticate matched protected routes before multipart/body parsing."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def protected(request: Request):
            config = request.app.state.settings
            if config.local_auth_enabled:
                owner = LOCAL_OWNER
            elif request.app.state.jwt_authenticator is not None:
                owner = await run_in_threadpool(request.app.state.jwt_authenticator.owner, request)
            else:
                raise AuthenticationRequired()
            request.state.authenticated_owner = owner
            if request.method != "POST":
                return await handler(request)
            # Authentication precedes even the declared-length check. The
            # protected POST currently accepts exactly one investigation upload.
            if (status := declared_body_status(request)) is not None:
                return request_limit_response(status)
            budget = BodyBudget()
            try:
                return await handler(budget.wrap(request))
            except (HTTPException, MultiPartException):
                if budget.exceeded:
                    return request_limit_response(413)
                raise
        return protected


def authenticated_owner(request: Request) -> str:
    owner = getattr(request.state, "authenticated_owner", None)
    if not isinstance(owner, str) or not owner:
        raise AuthenticationRequired()
    return owner
