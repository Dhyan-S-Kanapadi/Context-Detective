"""Trusted local authorization for disclosure of one already-public image URL."""
import argparse
from datetime import datetime, timezone
import os
import sys
from urllib.parse import urlsplit
from uuid import UUID

from sqlalchemy import select

from .db import session_factory
from .models import ImageSearchAuthorization, Investigation, Job


def validate_public_image_url(url):
    """Perform syntax checks; the provider must still check public DNS at use."""
    if not isinstance(url, str) or not url or len(url) > 4096 or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError("public image URL must be HTTPS without credentials or query parameters")
    try:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.port not in (None, 443) or parsed.query or parsed.fragment:
            raise ValueError("public image URL must be HTTPS without credentials or query parameters")
    except ValueError:
        raise ValueError("public image URL must be HTTPS without credentials or query parameters") from None
    return url


def authorize_public_image(factory, investigation_id, owner_scope, public_image_url):
    """Authorize an immutable URL only while this owner's job is queued."""
    if not isinstance(owner_scope, str) or not owner_scope.strip():
        raise ValueError("a trusted owner scope is required")
    public_image_url = validate_public_image_url(public_image_url)
    with factory.begin() as session:
        job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
        investigation = session.get(Investigation, investigation_id)
        if not job or not investigation or investigation.owner_scope != owner_scope or job.state != "queued":
            raise ValueError("investigation is not an eligible queued job for this owner")
        existing = session.get(ImageSearchAuthorization, investigation_id)
        if existing:
            if existing.public_image_url != public_image_url:
                raise ValueError("a different public image URL is already authorized")
            return "unchanged"
        session.add(ImageSearchAuthorization(investigation_id=investigation_id, public_image_url=public_image_url))
        return "created"


def authorized_public_image_for_lease(factory, investigation_id, owner_scope, lease_token):
    """Return an authorized URL only for the owner of a currently leased job."""
    with factory() as session:
        row = session.execute(
            select(Job, Investigation.owner_scope, ImageSearchAuthorization.public_image_url)
            .join(Investigation, Investigation.id == Job.investigation_id)
            .join(ImageSearchAuthorization, ImageSearchAuthorization.investigation_id == Job.investigation_id)
            .where(Job.investigation_id == investigation_id)
        ).one_or_none()
        if not row:
            return None
        job, actual_owner, image_url = row
        if actual_owner != owner_scope or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
            return None
        return image_url


def revoke_public_image(factory, investigation_id, owner_scope):
    """Remove future authorization; a request already in flight may continue."""
    if not isinstance(owner_scope, str) or not owner_scope.strip():
        raise ValueError("a trusted owner scope is required")
    with factory.begin() as session:
        job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
        investigation = session.get(Investigation, investigation_id)
        if not job or not investigation or investigation.owner_scope != owner_scope:
            raise ValueError("investigation is not accessible to this owner")
        existing = session.get(ImageSearchAuthorization, investigation_id)
        if existing is None:
            return "absent"
        session.delete(existing)
        return "revoked"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Authorize a queued investigation to disclose an already-public image URL.")
    parser.add_argument("--investigation-id", required=True, type=UUID)
    parser.add_argument("--owner-scope", required=True)
    parser.add_argument("--public-image-url")
    parser.add_argument("--confirm-public-image-disclosure", action="store_true")
    parser.add_argument("--revoke", action="store_true", help="Remove authorization for future requests")
    args = parser.parse_args(argv)
    if args.revoke:
        if args.public_image_url or args.confirm_public_image_disclosure:
            parser.error("--revoke cannot be combined with a URL or disclosure confirmation")
    elif not args.public_image_url or not args.confirm_public_image_disclosure:
        parser.error("--public-image-url and --confirm-public-image-disclosure are required")
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        print("DATABASE_URL is not configured", file=sys.stderr)
        return 2
    try:
        factory = session_factory(database_url)
        action = revoke_public_image(factory, args.investigation_id, args.owner_scope) if args.revoke else authorize_public_image(factory, args.investigation_id, args.owner_scope, args.public_image_url)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:
        print("authorization failed; check the database configuration", file=sys.stderr)
        return 1
    print("authorization " + action)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
