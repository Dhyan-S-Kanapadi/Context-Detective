import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker

from app.image_search_authorization import authorize_public_image, authorized_public_image_for_lease, main, revoke_public_image, validate_public_image_url
from app.models import ImageSearchAuthorization, Investigation, Job

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")


@pytest.mark.parametrize("url", ["http://example.test/a.png", "https://user:secret@example.test/a", "https://example.test/a?token=secret", "https://example.test/a#fragment", "https://example.test:bad/a", "https://example.test/white space"])
def test_rejects_unsafe_or_sensitive_url_forms(url):
    with pytest.raises(ValueError):
        validate_public_image_url(url)


def test_cli_requires_explicit_disclosure_confirmation(monkeypatch):
    monkeypatch.setattr("app.image_search_authorization.session_factory", lambda *_: pytest.fail("must not connect"))
    with pytest.raises(SystemExit):
        main(["--investigation-id", str(uuid.uuid4()), "--owner-scope", "owner", "--public-image-url", "https://example.test/a.png"])


def test_revoke_cannot_be_combined_with_new_disclosure(monkeypatch):
    monkeypatch.setattr("app.image_search_authorization.session_factory", lambda *_: pytest.fail("must not connect"))
    with pytest.raises(SystemExit):
        main(["--investigation-id", str(uuid.uuid4()), "--owner-scope", "owner", "--public-image-url", "https://example.test/a.png", "--revoke"])


@pytest.mark.skipif(not DATABASE_URL, reason="PostgreSQL test URL required")
def test_authorization_is_scoped_idempotent_and_queued_only():
    factory = sessionmaker(bind=create_engine(DATABASE_URL), expire_on_commit=False)
    owner = uuid.uuid4().hex
    with factory.begin() as session:
        investigation = Investigation(owner_scope=owner, claim="synthetic", timezone="UTC", status="queued")
        session.add(investigation); session.flush(); investigation_id = investigation.id
        session.add(Job(investigation_id=investigation_id, state="queued", attempt=0))
    try:
        with pytest.raises(ValueError):
            authorize_public_image(factory, investigation_id, "other-owner", "https://example.test/image.png")
        assert authorize_public_image(factory, investigation_id, owner, "https://example.test/image.png") == "created"
        assert authorize_public_image(factory, investigation_id, owner, "https://example.test/image.png") == "unchanged"
        with pytest.raises(ValueError):
            authorize_public_image(factory, investigation_id, owner, "https://example.test/other.png")
        with factory.begin() as session:
            job = session.get(Job, investigation_id)
            job.state = "running"; job.lease_token = owner; job.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=1)
        assert authorized_public_image_for_lease(factory, investigation_id, owner, owner) == "https://example.test/image.png"
        assert authorized_public_image_for_lease(factory, investigation_id, "other-owner", owner) is None
        assert authorized_public_image_for_lease(factory, investigation_id, owner, "wrong-token") is None
        with pytest.raises(ValueError):
            authorize_public_image(factory, investigation_id, owner, "https://example.test/image.png")
        with factory() as session:
            assert session.get(ImageSearchAuthorization, investigation_id).public_image_url == "https://example.test/image.png"
        with pytest.raises(ValueError):
            revoke_public_image(factory, investigation_id, "other-owner")
        assert revoke_public_image(factory, investigation_id, owner) == "revoked"
        assert authorized_public_image_for_lease(factory, investigation_id, owner, owner) is None
        assert revoke_public_image(factory, investigation_id, owner) == "absent"
        with factory.begin() as session:
            session.get(Job, investigation_id).lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        assert authorized_public_image_for_lease(factory, investigation_id, owner, owner) is None
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id == investigation_id))
        with factory() as session:
            assert session.get(ImageSearchAuthorization, investigation_id) is None
        factory.kw["bind"].dispose()
