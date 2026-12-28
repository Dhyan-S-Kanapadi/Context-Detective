import pytest

from app.run_worker import validate_worker_configuration


def test_image_query_requires_stored_retrieval():
    with pytest.raises(ValueError, match="image query requires stored retrieval"):
        validate_worker_configuration({"DATABASE_URL": "configured", "CONTEXT_DETECTIVE_IMAGE_QUERY_ENABLED": "true"})


def test_image_discovery_requires_explicit_configuration():
    with pytest.raises(ValueError, match="image discovery requires stored retrieval"):
        validate_worker_configuration({"DATABASE_URL": "configured", "CONTEXT_DETECTIVE_IMAGE_DISCOVERY_ENABLED": "true"})
    settings = {"DATABASE_URL": "configured", "CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED": "true", "CONTEXT_DETECTIVE_IMAGE_DISCOVERY_ENABLED": "true", "CONTEXT_DETECTIVE_UPLOAD_DIRECTORY": "/uploads"}
    with pytest.raises(ValueError, match="SERPAPI_API_KEY"):
        validate_worker_configuration(settings)
    settings.update({"SERPAPI_API_KEY": "secret", "CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY": "/evidence"})
    validate_worker_configuration(settings)


def test_default_worker_requires_only_database():
    validate_worker_configuration({"DATABASE_URL": "configured"})


def test_web_discovery_requires_stored_retrieval():
    with pytest.raises(ValueError, match="requires stored retrieval"):
        validate_worker_configuration({"DATABASE_URL": "configured", "CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED": "true"})


def test_enabled_web_discovery_requires_explicit_configuration():
    settings = {"DATABASE_URL": "configured", "CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED": "true", "CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED": "true", "CONTEXT_DETECTIVE_UPLOAD_DIRECTORY": "/uploads", "TAVILY_API_KEY": "secret"}
    with pytest.raises(ValueError, match="CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY") as exc:
        validate_worker_configuration(settings)
    assert "secret" not in str(exc.value)
    settings["CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY"] = "/evidence"
    validate_worker_configuration(settings)
