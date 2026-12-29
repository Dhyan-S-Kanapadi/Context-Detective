import json
import uuid
from types import SimpleNamespace

import pytest
from PIL import Image

from app import retrieval_eval


def test_evaluation_calculates_metrics_without_passing_labels():
    first, second, third = [str(uuid.uuid4()) for _ in range(3)]
    cases = retrieval_eval.validate_cases([
        {"query": "first query", "owner_scope": "owner", "expected_source_ids": [first, second]},
        {"query": "second query", "owner_scope": None, "expected_source_ids": [third]},
        {"query": "third query", "owner_scope": None, "expected_source_ids": [third]},
    ])
    calls = []
    def search(query, owner, limit, image_path):
        calls.append((query, owner, limit, image_path))
        ids = {"first query": [second, second], "second query": [first, third], "third query": []}[query]
        return [SimpleNamespace(source_id=value) for value in ids]
    result = retrieval_eval.evaluate_cases(cases, search, 3)
    assert result == {"cases": 3, "limit": 3, "query_mode": "text", "macro_recall_at_k": pytest.approx(0.5),
                      "mrr_at_k": pytest.approx(0.5), "zero_hit_cases": 1}
    assert calls == [("first query", "owner", 3, None), ("second query", None, 3, None), ("third query", None, 3, None)]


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


def test_evaluation_rejects_mixed_modalities():
    source_id = str(uuid.uuid4())
    cases = [{"query": "a", "owner_scope": None, "expected_source_ids": [source_id]},
             {"query": "b", "owner_scope": None, "expected_source_ids": [source_id], "image_path": "b.png"}]
    with pytest.raises(ValueError, match="separately"):
        retrieval_eval.validate_cases(cases)


def test_query_image_stays_within_root_and_is_validated(tmp_path, monkeypatch):
    root = tmp_path / "images"
    root.mkdir()
    Image.new("RGB", (2, 2), "blue").save(root / "valid.png")
    with retrieval_eval.load_query_image(root, "valid.png") as image:
        assert image.size == (2, 2)
    outside = tmp_path / "outside.png"
    Image.new("RGB", (2, 2), "red").save(outside)
    with pytest.raises(ValueError):
        retrieval_eval.load_query_image(root, "../outside.png")
    with pytest.raises(ValueError):
        retrieval_eval.load_query_image(root, str(outside))
    try:
        (root / "escape.png").symlink_to(outside)
    except OSError:
        pass  # Symlink creation can require elevated privileges on Windows.
    else:
        with pytest.raises(ValueError):
            retrieval_eval.load_query_image(root, "escape.png")
    (root / "broken.png").write_bytes(b"not an image")
    with pytest.raises(Exception):
        retrieval_eval.load_query_image(root, "broken.png")
    monkeypatch.setattr(retrieval_eval, "MAX_IMAGE_PIXELS", 3)
    with pytest.raises(ValueError, match="excessive"):
        retrieval_eval.load_query_image(root, "valid.png")
    monkeypatch.setattr(retrieval_eval, "MAX_BYTES", 1)
    with pytest.raises(ValueError, match="size"):
        retrieval_eval.load_query_image(root, "valid.png")


def test_multimodal_cli_passes_image_vector_without_labels(monkeypatch, tmp_path, capsys):
    source_id = str(uuid.uuid4())
    image_root = tmp_path / "images"
    image_root.mkdir()
    Image.new("RGB", (2, 2), "blue").save(image_root / "query.png")
    dataset = tmp_path / "cases.json"
    dataset.write_text(json.dumps([{"query": "synthetic", "owner_scope": None, "expected_source_ids": [source_id], "image_path": "query.png"}]), encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", "secret-connection")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    class Provider:
        identity = SimpleNamespace(model="synthetic", revision="test", dimension=2)
        def __init__(self, cache_folder): pass
        def segment_text(self, text): return [text]
        def embed_texts(self, texts): return [[1.0, 0.0]]
        def embed_images(self, images):
            assert images[0].size == (2, 2)
            return [[0.0, 1.0]]
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(retrieval_eval, "ClipProvider", Provider)
    monkeypatch.setattr(retrieval_eval, "session_factory", lambda url: Session)
    def retrieve(session, **kwargs):
        assert kwargs["query_image_vector"] == [0.0, 1.0]
        assert source_id not in str(kwargs)
        return [SimpleNamespace(source_id=source_id)]
    monkeypatch.setattr(retrieval_eval, "retrieve_evidence", retrieve)
    assert retrieval_eval.main(["--dataset", str(dataset), "--model-cache", "unused", "--image-root", str(image_root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["query_mode"] == "multimodal" and result["macro_recall_at_k"] == 1.0
