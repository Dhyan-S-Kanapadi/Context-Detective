from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator, FormatChecker, RefResolver
from openapi_spec_validator import validate


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPOSITORY_ROOT / "contracts" / "openapi.yaml"
FIXTURE_DIRECTORY = REPOSITORY_ROOT / "contracts" / "fixtures"


def load_contract() -> dict:
    return yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


def component_validator(contract: dict, component: str) -> Draft202012Validator:
    resolver = RefResolver(CONTRACT_PATH.as_uri(), contract)
    schema = contract["components"]["schemas"][component]
    return Draft202012Validator(schema, resolver=resolver, format_checker=FormatChecker())


def fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIRECTORY / name).read_text(encoding="utf-8"))


def test_openapi_document_is_valid() -> None:
    validate(load_contract())


@pytest.mark.parametrize(
    ("name", "component"),
    [
        ("create-accepted.json", "CreateInvestigationResponse"),
        ("queued.json", "Investigation"),
        ("running.json", "Investigation"),
        ("completed-supported.json", "Investigation"),
        ("completed-contradicted.json", "Investigation"),
        ("completed-insufficient-evidence.json", "Investigation"),
        ("failed-investigation.json", "Investigation"),
        ("history-populated.json", "InvestigationPage"),
        ("history-empty.json", "InvestigationPage"),
        ("validation-error.json", "ErrorResponse"),
    ],
)
def test_fixture_matches_canonical_schema(name: str, component: str) -> None:
    validator = component_validator(load_contract(), component)
    assert not list(validator.iter_errors(fixture(name)))


@pytest.mark.parametrize(
    "name",
    [
        "queued.json",
        "running.json",
        "completed-supported.json",
        "completed-contradicted.json",
        "completed-insufficient-evidence.json",
        "failed-investigation.json",
    ],
)
def test_investigation_fixture_state_is_consistent(name: str) -> None:
    investigation = fixture(name)
    status = investigation["status"]
    if status == "completed":
        assert investigation["stage"] is None
        assert investigation["report"] is not None
        assert investigation["error"] is None
    elif status == "failed":
        assert investigation["stage"] is None
        assert investigation["report"] is None
        assert investigation["error"] is not None
    else:
        assert investigation["report"] is None
        assert investigation["error"] is None
