import hashlib
import json
from pathlib import Path
import uuid

import pytest

from app.storage_audit import Budget, Reference, audit_root, main


def ref(root, data=b"original", *, evidence=False, kind="upload", actual=None, size=None):
    digest = hashlib.sha256(data).hexdigest()
    key = f"original/{digest[:2]}/{uuid.uuid4().hex}" if evidence else f"original/{uuid.uuid4().hex}"
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if actual is None else actual)
    return Reference(kind, str(uuid.uuid4()), key, digest, len(data) if size is None and not evidence else size)


def test_audit_finds_missing_changed_oversized_and_unreferenced(tmp_path):
    good = ref(tmp_path)
    corrupt = ref(tmp_path, actual=b"changed!")
    wrong_size = ref(tmp_path, size=100)
    missing = ref(tmp_path)
    (tmp_path / missing.key).unlink()
    orphan = ref(tmp_path)
    stage = tmp_path / ("."+uuid.uuid4().hex+".tmp")
    stage.write_bytes(b"in progress")
    large = ref(tmp_path)
    with (tmp_path / large.key).open("r+b") as file:
        file.truncate(10*1024*1024+1)
    result = audit_root(tmp_path, [good, corrupt, wrong_size, missing, large])
    assert result["counts"] == {"verified":1, "hash_mismatch":1, "size_mismatch":1, "missing":1,
                                "oversized":1, "unreferenced_candidate":1, "staged_candidate":1}
    assert not result["deletion_authorized"]
    assert (tmp_path/orphan.key).exists() and stage.exists()
    assert str(tmp_path) not in json.dumps(result)


def test_evidence_article_and_image_distinguish_old_unrecorded_and_invalid(tmp_path):
    good = ref(tmp_path, evidence=True, kind="image")
    article = ref(tmp_path, evidence=True, kind="article")
    wrong = Reference("article", "bad", "../secret", article.digest)
    old = Reference("article", "old", None, None)
    result = audit_root(tmp_path, [good, article, wrong, old], evidence=True)
    assert result["counts"] == {"verified":2, "invalid_reference":1, "unrecorded":1}
    assert "../secret" not in json.dumps(result)


@pytest.mark.skipif(not hasattr(Path, "symlink_to"), reason="symlink required")
def test_refuses_symlink_directory_and_symlink_original(tmp_path):
    root = tmp_path/"root"
    root.mkdir()
    outside = tmp_path/"outside"
    outside.mkdir()
    sample = ref(outside)
    try:
        (root/"original").symlink_to(outside/"original", target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unsupported")
    result = audit_root(root, [sample])
    assert result["counts"]["unsafe_path"] >= 1
    assert result["counts"].get("verified", 0) == 0
    (root/"original").unlink()
    (root/"original").mkdir()
    (root/sample.key).symlink_to(outside/sample.key)
    assert audit_root(root,[sample])["counts"].get("verified",0) == 0


def test_reference_limit_suppresses_unreferenced_candidates(tmp_path):
    one, two = ref(tmp_path), ref(tmp_path)
    result = audit_root(tmp_path, [one,two], budget=Budget(references=1, entries=20, bytes=100))
    assert result["scan_incomplete"]
    assert "unreferenced_candidate" not in result["counts"]


def test_byte_and_entry_budgets_are_explicit(tmp_path):
    one = ref(tmp_path, b"12345678")
    result = audit_root(tmp_path, [one], budget=Budget(references=2, entries=0, bytes=4))
    assert result["scan_incomplete"]
    assert result["counts"]["byte_budget_exhausted"] == 1


def test_cli_refuses_overlapping_or_missing_roots(tmp_path, capsys):
    assert main(["--database-url","not-used","--upload-root",str(tmp_path),"--evidence-root",str(tmp_path)]) == 1
    assert str(tmp_path) not in capsys.readouterr().err


def test_malformed_reference_suppresses_orphan_conclusions(tmp_path):
    one = ref(tmp_path)
    legacy = Reference("upload", "legacy", "original/../"+one.key, one.digest, one.size)
    result = audit_root(tmp_path, [legacy])
    assert result["unreferenced_candidates_suppressed"]
    assert "unreferenced_candidate" not in result["counts"]
    assert result["counts"]["invalid_reference"] == 1
    assert (tmp_path/one.key).exists()
