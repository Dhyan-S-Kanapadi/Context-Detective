import json
import uuid
from types import SimpleNamespace

import pytest

from app import retrieval_eval


def test_evaluation_calculates_metrics_without_passing_labels():
    first, second, third = [str(uuid.uuid4()) for _ in range(3)]
    cases = retrieval_eval.validate_cases([
        {"query": "first query", "owner_scope": "owner", "expected_source_ids": [first, second]},
        {"query": "second query", "owner_scope": None, "expected_source_ids": [third]},
        {"query": "third query", "owner_scope": None, "expected_source_ids": [third]},
    ])
    calls = []
    def search(query, owner, limit):
        calls.append((query, owner, limit))
        ids = {"first query": [second, second], "second query": [first, third], "third query": []}[query]
        return [SimpleNamespace(source_id=value) for value in ids]
    result = retrieval_eval.evaluate_cases(cases, search, 3)
    assert result == {"cases": 3, "limit": 3, "macro_recall_at_k": pytest.approx(0.5),
                      "mrr_at_k": pytest.approx(0.5), "zero_hit_cases": 1}
    assert calls == [("first query", "owner", 3), ("second query", None, 3), ("third query", None, 3)]


@pytest.mark.parametrize("data", [[], [{}], [{"query": "", "owner_scope": None, "expected_source_ids": [str(uuid.uuid4())]}],
                                   [{"query": "x", "owner_scope": None, "expected_source_ids": ["not-a-uuid"]}]])
def test_invalid_cases_are_rejected(data):
    with pytest.raises(ValueError):
        retrieval_eval.validate_cases(data)


def test_cli_requires_database_without_opening_model(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(retrieval_eval, "ClipProvider", lambda **kwargs: pytest.fail("model must not load"))
    assert retrieval_eval.main(["--dataset", str(tmp_path / "missing.json"), "--model-cache", "unused"]) == 2
    assert "DATABASE_URL" in capsys.readouterr().err


def test_cli_uses_query_only_and_outputs_aggregate_metrics(monkeypatch, tmp_path, capsys):
    source_id = str(uuid.uuid4())
    dataset = tmp_path / "cases.json"
    dataset.write_text(json.dumps([{"query": "synthetic query", "owner_scope": "owner", "expected_source_ids": [source_id]}]), encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", "secret-connection")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    inputs = []
    class Provider:
        identity = SimpleNamespace(model="synthetic", revision="test", dimension=2)
        def __init__(self, cache_folder): pass
        def segment_text(self, text): inputs.append(text); return [text]
        def embed_texts(self, texts): return [[1.0, 0.0] for _ in texts]
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(retrieval_eval, "ClipProvider", Provider)
    monkeypatch.setattr(retrieval_eval, "session_factory", lambda url: Session)
    def retrieve(session, **kwargs):
        assert kwargs["query_text"] == "synthetic query" and kwargs["owner_scope"] == "owner"
        assert source_id not in str(kwargs)
        return [SimpleNamespace(source_id=source_id)]
    monkeypatch.setattr(retrieval_eval, "retrieve_evidence", retrieve)
    assert retrieval_eval.main(["--dataset", str(dataset), "--model-cache", "unused"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["macro_recall_at_k"] == 1.0
    assert "secret-connection" not in output.out + output.err and source_id not in output.out
    assert inputs == ["synthetic query"]
