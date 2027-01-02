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


def test_context_report_requires_stored_retrieval():
    with pytest.raises(ValueError, match="context report requires stored retrieval"):
        validate_worker_configuration({"DATABASE_URL": "configured",
                                       "CONTEXT_DETECTIVE_CONTEXT_REPORT_ENABLED": "true"})
    validate_worker_configuration({"DATABASE_URL": "configured",
                                   "CONTEXT_DETECTIVE_CONTEXT_REPORT_ENABLED": "true",
                                   "CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED": "true",
                                   "CONTEXT_DETECTIVE_UPLOAD_DIRECTORY": "/uploads"})


def test_local_nli_requires_context_reports_and_model_directory():
    with pytest.raises(ValueError, match="local NLI requires context reports"):
        validate_worker_configuration({"DATABASE_URL": "configured",
                                       "CONTEXT_DETECTIVE_LOCAL_NLI_ENABLED": "true"})
    env = {"DATABASE_URL": "configured", "CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED": "true",
           "CONTEXT_DETECTIVE_CONTEXT_REPORT_ENABLED": "true", "CONTEXT_DETECTIVE_UPLOAD_DIRECTORY": "/uploads",
           "CONTEXT_DETECTIVE_LOCAL_NLI_ENABLED": "true"}
    with pytest.raises(ValueError, match="CONTEXT_DETECTIVE_NLI_MODEL_DIRECTORY"):
        validate_worker_configuration(env)
    env["CONTEXT_DETECTIVE_NLI_MODEL_DIRECTORY"] = "/local/nli"
    validate_worker_configuration(env)


def test_wikimedia_explicitly_selected_needs_no_paid_key():
    settings={"DATABASE_URL":"configured","CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED":"true",
              "CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED":"true","CONTEXT_DETECTIVE_UPLOAD_DIRECTORY":"/uploads",
              "CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY":"/evidence",
              "CONTEXT_DETECTIVE_TEXT_SEARCH_PROVIDER":"wikimedia"}
    validate_worker_configuration(settings)
    settings["CONTEXT_DETECTIVE_TEXT_SEARCH_PROVIDER"]="unknown"
    with pytest.raises(ValueError,match="unsupported text-search provider"):
        validate_worker_configuration(settings)


def offline_environment():
    return {
        "DATABASE_URL": "configured",
        "CONTEXT_DETECTIVE_OFFLINE_EVIDENCE_ENABLED": "true",
        "CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED": "true",
        "CONTEXT_DETECTIVE_IMAGE_QUERY_ENABLED": "true",
        "CONTEXT_DETECTIVE_CONTEXT_REPORT_ENABLED": "true",
        "CONTEXT_DETECTIVE_LOCAL_NLI_ENABLED": "true",
        "CONTEXT_DETECTIVE_LOCAL_OCR_ENABLED": "true",
        "CONTEXT_DETECTIVE_UPLOAD_DIRECTORY": "/uploads",
        "CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY": "/evidence",
        "CONTEXT_DETECTIVE_VERIFIED_CLIP_CACHE": "/models/clip-cache",
        "CONTEXT_DETECTIVE_NLI_MODEL_DIRECTORY": "/models/nli",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "ORT_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }


def test_complete_offline_worker_configuration():
    validate_worker_configuration(offline_environment())


@pytest.mark.parametrize("flag", ["WEB_DISCOVERY", "IMAGE_DISCOVERY"])
def test_offline_worker_rejects_external_discovery(flag):
    with pytest.raises(ValueError, match="prohibits external discovery"):
        validate_worker_configuration(offline_environment() | {
            "CONTEXT_DETECTIVE_" + flag + "_ENABLED": "true"})


@pytest.mark.parametrize("key", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                 "ORT_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY",
                                 "CONTEXT_DETECTIVE_VERIFIED_CLIP_CACHE",
                                 "CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY",
                                 "CONTEXT_DETECTIVE_LOCAL_OCR_ENABLED"])
def test_offline_worker_refuses_missing_or_disabled_dependencies(key):
    env = offline_environment()
    del env[key]
    with pytest.raises(ValueError):
        validate_worker_configuration(env)
