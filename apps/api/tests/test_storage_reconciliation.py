import json

import pytest

from app.evidence_storage import EvidenceStore
from app.storage_audit import Budget, Reference
from app.storage_reconciliation import main, read_ledger, reconcile
from test_storage_audit import ref


def test_report_tracks_duplicate_ledger_lines_without_mutating(tmp_path):
    store = EvidenceStore(str(tmp_path))
    matched = ref(tmp_path, evidence=True, kind="article")
    orphan = ref(tmp_path, evidence=True)
    missing = ref(tmp_path, evidence=True)
    (tmp_path / missing.key).unlink()
    store.record_reconciliation_needed("op1", [matched.key, orphan.key], "OperationalError")
    store.record_reconciliation_needed("op2", [matched.key, missing.key], "OperationalError")
    before = (tmp_path / ".reconciliation-needed.jsonl").read_bytes()
    result = reconcile(tmp_path, read_ledger(tmp_path), [matched])
    by_key = {row["storage_key"]: row for row in result["findings"]}
    assert by_key[matched.key]["ledger_lines"] == [1, 2]
    assert by_key[matched.key]["status"] == "referenced_verified"
    assert by_key[orphan.key]["status"] == "no_reference_observed"
    assert by_key[orphan.key]["file_presence"] == "present_unverified"
    assert by_key[missing.key]["file_presence"] == "missing"
    assert not result["deletion_authorized"] and not result["transaction_outcome_proven"]
    assert (tmp_path / ".reconciliation-needed.jsonl").read_bytes() == before
    assert (tmp_path / orphan.key).exists()


def test_conflicting_or_corrupt_references_need_review(tmp_path):
    store = EvidenceStore(str(tmp_path))
    good = ref(tmp_path, evidence=True, kind="image")
    store.record_reconciliation_needed("op", [good.key], "OperationalError")
    other = Reference("article", "other", good.key, good.digest[:2] + "0" * 62)
    result = reconcile(tmp_path, read_ledger(tmp_path), [good, other])
    item = result["findings"][0]
    assert item["status"] == "referenced_needs_review"
    assert item["integrity_counts"] == {"verified": 1, "hash_mismatch": 1}
    assert reconcile(tmp_path, read_ledger(tmp_path), [good], budget=Budget(bytes=1))["findings"][0]["status"] == "referenced_needs_review"


@pytest.mark.parametrize("truncate", [True, False])
def test_incomplete_or_legacy_paths_suppress_absence(tmp_path, truncate):
    store = EvidenceStore(str(tmp_path))
    candidate = ref(tmp_path, evidence=True)
    store.record_reconciliation_needed("op", [candidate.key], "OperationalError")
    legacy = Reference("image", "legacy", "original/../" + candidate.key, candidate.digest)
    result = reconcile(tmp_path, read_ledger(tmp_path), [legacy], budget=Budget(references=0 if truncate else 10))
    assert not result["reference_scan_complete"]
    assert result["findings"][0]["status"] == "reference_indeterminate"


@pytest.mark.parametrize("payload", [
    b'{"operation_id":"op","storage_keys":[],"error_type":"OperationalError"}',
    b'{"operation_id":"op","storage_keys":[],"error_type":"OperationalError","secret":"private"}\n',
    b'{"operation_id":"op","storage_keys":["../../secret"],"error_type":"OperationalError"}\n',
    b'{"operation_id":"op","operation_id":"op","storage_keys":[],"error_type":"Error"}\n',
    b' ' * (1024 * 1024 + 1),
])
def test_malformed_ledger_fails_closed_without_leak(tmp_path, capsys, payload):
    (tmp_path / ".reconciliation-needed.jsonl").write_bytes(payload)
    assert main(["--database-url", "private-db", "--evidence-root", str(tmp_path)]) == 1
    result = capsys.readouterr()
    assert not result.out and "private" not in result.err and str(tmp_path) not in result.err


def test_symlink_ledger_not_followed(tmp_path, capsys):
    outside = tmp_path / "outside"
    outside.write_text("private")
    root = tmp_path / "root"
    root.mkdir()
    try:
        (root / ".reconciliation-needed.jsonl").symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation unsupported")
    assert main(["--database-url", "unused", "--evidence-root", str(root)]) == 1
    assert "private" not in capsys.readouterr().err


def test_missing_ledger_is_not_a_clean_audit(tmp_path, capsys):
    assert main(["--database-url", "unused", "--evidence-root", str(tmp_path)]) == 2
    assert json.loads(capsys.readouterr().out)["ledger_status"] == "missing"
