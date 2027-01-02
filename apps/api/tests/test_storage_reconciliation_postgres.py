import json
import os
import uuid

import pytest
from sqlalchemy import delete
from sqlalchemy.exc import OperationalError

from app.db import session_factory
from app.evidence_repository import UncertainCommitError, commit_with_finalized_files
from app.evidence_storage import EvidenceStore
from app.models import EvidenceSource
from app.storage_audit import reference_rows, valid_key
from app.storage_reconciliation import main

DATABASE_URL = os.getenv("POSTGRES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="isolated PostgreSQL required")


class LostAcknowledgment:
    def __init__(self, session, commit_first):
        self.session = session
        self.commit_first = commit_first

    def commit(self):
        if self.commit_first:
            self.session.commit()
        raise OperationalError("COMMIT", {}, ConnectionError("simulated lost acknowledgement"))

    def rollback(self):
        self.session.rollback()


def test_real_commit_and_rollback_both_retain_then_reconcile(tmp_path, capsys):
    factory = session_factory(DATABASE_URL)
    store = EvidenceStore(str(tmp_path))
    owner = uuid.uuid4().hex
    by_outcome = {}
    try:
        for committed in (True, False):
            staged, digest, _ = store.stage_bytes(b"synthetic private article")
            key = store.finalize(staged, digest)
            by_outcome[committed] = key
            with factory() as session:
                def persist():
                    session.add(EvidenceSource(
                        source_url="https://example.test/incident", title="private title",
                        owner_scope=owner, visibility="private", source_identity=str(uuid.uuid4()),
                        content_hash=digest,
                        provenance={"article_storage_key": key, "article_sha256": digest}))
                    session.flush()
                with pytest.raises(UncertainCommitError):
                    commit_with_finalized_files(LostAcknowledgment(session, committed), store, [key], persist)
        with factory() as session:
            before = list(reference_rows(session, True, 10001))
            complete = len(before) <= 10000 and all(r.key is None or valid_key(r.key, True) for r in before)
        ledger = tmp_path / ".reconciliation-needed.jsonl"
        before_ledger = ledger.read_bytes()
        assert main(["--database-url", DATABASE_URL, "--evidence-root", str(tmp_path)]) == 2
        output = capsys.readouterr().out
        assert all(secret not in output for secret in (owner, "private title", DATABASE_URL, str(tmp_path), "synthetic private article"))
        data = json.loads(output)
        result = {item["storage_key"]: item for item in data["findings"]}
        assert result[by_outcome[True]]["status"] == "referenced_verified"
        assert result[by_outcome[False]]["status"] == ("no_reference_observed" if complete else "reference_indeterminate")
        assert result[by_outcome[False]]["file_presence"] == "present_unverified"
        assert len(result) == 2 and data["transaction_outcome_proven"] is False
        assert ledger.read_bytes() == before_ledger
        assert all(store.read(key) == b"synthetic private article" for key in by_outcome.values())
        with factory() as session:
            assert list(reference_rows(session, True, 10001)) == before
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope == owner))
