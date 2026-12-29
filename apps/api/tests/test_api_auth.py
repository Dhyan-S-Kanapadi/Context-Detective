import pytest
from fastapi.testclient import TestClient

from app.main import Settings, create_app


@pytest.mark.parametrize("environment", ["production", "staging", "dev", "Development", "", "unknown"])
def test_shared_local_access_requires_exact_allowed_environment(tmp_path, environment):
    with pytest.raises(ValueError, match="explicit development or test"):
        Settings(environment, "127.0.0.1", 8000, "", True, str(tmp_path))


def test_missing_environment_does_not_enable_shared_auth(monkeypatch):
    monkeypatch.delenv("CONTEXT_DETECTIVE_ENV", raising=False)
    monkeypatch.setenv("CONTEXT_DETECTIVE_LOCAL_AUTH_ENABLED", "true")
    with pytest.raises(ValueError, match="explicit development or test"):
        Settings.from_environment()


@pytest.mark.parametrize("environment", ["production", "staging", "development"])
def test_protected_routes_reject_without_auth_and_no_db_access(tmp_path, environment):
    client = TestClient(create_app(Settings(environment, "127.0.0.1", 8000, "", False, str(tmp_path))))
    assert client.get("/health").status_code == 200
    for response in (client.get("/api/v1/investigations"),
                     client.get("/api/v1/investigations/00000000-0000-0000-0000-000000000001"),
                     client.post("/api/v1/investigations", data={"claim":"test"}, files={"image":("test.png",b"invalid","image/png")})):
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "authentication_required"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("environment", ["development", "test"])
def test_explicit_development_auth_still_reaches_db_dependency(tmp_path, environment):
    client = TestClient(create_app(Settings(environment, "127.0.0.1", 8000, "", True, str(tmp_path))))
    assert client.get("/api/v1/investigations").status_code == 503
