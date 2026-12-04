import hashlib
import json
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError, OperationalError

from app.evidence_repository import UncertainCommitError, commit_with_finalized_files
from app.evidence_storage import EvidenceStore


def _finalize(store, source):
    staged, digest, _ = store.stage(source)
    return store.finalize(staged, digest), digest


def test_success_preserves_finalized_original_bytes(tmp_path: Path) -> None:
    source = tmp_path / "image.bin"; source.write_bytes(b"image bytes")
    store = EvidenceStore(str(tmp_path / "store"))
    key, digest = _finalize(store, source)
    assert store.read(key) == b"image bytes"
    assert hashlib.sha256(store.read(key)).hexdigest() == digest


def test_failed_operation_cleans_only_its_new_file(tmp_path: Path) -> None:
    store = EvidenceStore(str(tmp_path / "store"))
    old = tmp_path / "old"; old.write_bytes(b"old")
    fresh = tmp_path / "fresh"; fresh.write_bytes(b"fresh")
    old_key, _ = _finalize(store, old); fresh_key, _ = _finalize(store, fresh)
    store.compensate(fresh_key, None)
    assert store.read(old_key) == b"old"
    with pytest.raises(FileNotFoundError): store.read(fresh_key)


def test_failed_update_preserves_previous_original(tmp_path: Path) -> None:
    store = EvidenceStore(str(tmp_path / "store"))
    previous = tmp_path / "previous"; previous.write_bytes(b"previous")
    replacement = tmp_path / "replacement"; replacement.write_bytes(b"replacement")
    old_key, _ = _finalize(store, previous); new_key, _ = _finalize(store, replacement)
    store.compensate(new_key, None)
    assert store.read(old_key) == b"previous"


class _UnknownCommitSession:
    def __init__(self): self.rollbacks = 0
    def commit(self): raise OperationalError("COMMIT", {}, ConnectionError("connection lost"))
    def rollback(self): self.rollbacks += 1


def test_unknown_commit_error_retains_files_and_records_reconciliation(tmp_path: Path) -> None:
    store = EvidenceStore(str(tmp_path / "store")); source = tmp_path / "new"; source.write_bytes(b"new")
    key, _ = _finalize(store, source); session = _UnknownCommitSession()
    with pytest.raises(UncertainCommitError):
        commit_with_finalized_files(session, store, [key], lambda: None, operation_id="op-uncertain")
    assert session.rollbacks == 1
    assert store.read(key) == b"new"
    assert json.loads((tmp_path / "store" / ".reconciliation-needed.jsonl").read_text()) == {
        "error_type": "OperationalError", "operation_id": "op-uncertain", "storage_keys": [key]
    }


def test_cleanup_error_does_not_mask_known_database_error(tmp_path: Path, monkeypatch) -> None:
    store = EvidenceStore(str(tmp_path / "store")); source = tmp_path / "new"; source.write_bytes(b"new")
    key, _ = _finalize(store, source)
    monkeypatch.setattr(store, "compensate", lambda *_: (_ for _ in ()).throw(OSError("cleanup failed")))
    with pytest.raises(IntegrityError):
        commit_with_finalized_files(_UnknownCommitSession(), store, [key], lambda: (_ for _ in ()).throw(IntegrityError("INSERT", {}, Exception())))
    assert store.read(key) == b"new"
