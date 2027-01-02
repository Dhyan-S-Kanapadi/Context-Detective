"""Read-only reconciliation of evidence files retained after uncertain COMMIT.

The ledger is a best-effort incident record, not proof of a transaction result.
Never delete, move, rewrite, or mark a ledger record resolved here.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
import re
import stat
import sys

from sqlalchemy import text

from .db import session_factory
from .storage_audit import (
    Budget, MAX_REFERENCES, inspect_original, reference_rows, safe_root, valid_key,
)

MAX_LEDGER_BYTES = 1024 * 1024
MAX_LEDGER_KEYS = 1000
MAX_LEDGER_RECORDS = 1000
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate ledger field")
        result[key] = value
    return result


def read_ledger(root):
    """Bound and validate the entire ledger before drawing any conclusion."""
    path = root / ".reconciliation-needed.jsonl"
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("unsafe ledger")
    except FileNotFoundError:
        return None
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_LEDGER_BYTES:
            raise ValueError("unsafe or oversized ledger")
        data = stream.read(MAX_LEDGER_BYTES + 1)
        after = os.fstat(stream.fileno())
        if (len(data) > MAX_LEDGER_BYTES or len(data) != before.st_size
                or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("ledger changed during read")
    if data and not data.endswith(b"\n"):
        raise ValueError("incomplete ledger record")
    tracked = defaultdict(list)
    lines = data.splitlines()
    if len(lines) > MAX_LEDGER_RECORDS:
        raise ValueError("too many ledger records")
    for number, line in enumerate(lines, 1):
        entry = json.loads(line, object_pairs_hook=_object)
        if (not isinstance(entry, dict) or set(entry) != {"operation_id", "storage_keys", "error_type"}
                or any(not isinstance(entry[field], str) or not IDENTIFIER.fullmatch(entry[field])
                       for field in ("operation_id", "error_type"))
                or not isinstance(entry["storage_keys"], list)):
            raise ValueError("invalid ledger record")
        for key in entry["storage_keys"]:
            if not valid_key(key, True):
                raise ValueError("invalid ledger key")
            if key not in tracked and len(tracked) >= MAX_LEDGER_KEYS:
                raise ValueError("too many ledger keys")
            if number not in tracked[key]:
                tracked[key].append(number)
    return dict(tracked)


def _presence(root, key):
    # No read of unreferenced bytes; no following symlinks in trusted roots.
    path = root
    parts = key.split("/")
    try:
        for index, part in enumerate(parts):
            path = path / part
            mode = path.lstat().st_mode
            if not (stat.S_ISREG(mode) if index == len(parts) - 1 else stat.S_ISDIR(mode)):
                return "unsafe_path"
        return "present_unverified"
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unreadable"


def reconcile(root, tracked, references, *, budget=None):
    """Compare tracked generated keys with one bounded DB reference snapshot."""
    root = safe_root(root)
    budget = budget or Budget()
    matched = defaultdict(list)
    complete = True
    for ref in references:
        if budget.references <= 0:
            complete = False
            break
        budget.references -= 1
        if ref.key is not None and not valid_key(ref.key, True):
            # A malformed path might alias an original. No absence inference.
            complete = False
        elif ref.key in tracked:
            matched[ref.key].append(ref)
    findings = []
    counts = Counter()
    for key, lines in sorted(tracked.items()):
        refs = matched[key]
        presence = _presence(root, key)
        if refs:
            # Multiple current rows could disagree on the expected digest; do
            # not call an original verified unless every matched row verifies.
            outcomes = Counter(inspect_original(root, ref, True, budget) for ref in refs)
            status = ("referenced_verified" if set(outcomes) == {"verified"} and presence == "present_unverified"
                      else "referenced_needs_review")
        else:
            outcomes = {}
            status = "no_reference_observed" if complete else "reference_indeterminate"
        counts[status] += 1
        findings.append({"storage_key": key, "ledger_lines": lines, "status": status,
                         "matched_reference_count": len(refs),
                         "integrity_counts": dict(outcomes),
                         "file_presence": presence})
    return {"count_by_status": dict(counts), "findings": findings,
            "reference_scan_complete": complete, "deletion_authorized": False,
            "transaction_outcome_proven": False}


def main(argv=None, factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--evidence-root", required=True)
    args = parser.parse_args(argv)
    try:
        if not args.database_url:
            raise ValueError("database required")
        root = safe_root(args.evidence_root)
        tracked = read_ledger(root)
        if tracked is None:
            print(json.dumps({"scope": "read_only_non_atomic_reconciliation",
                              "ledger_status": "missing", "deletion_authorized": False}))
            return 2
        factory = factory or session_factory(args.database_url)
        with factory() as session:
            session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
            result = reconcile(root, tracked, reference_rows(session, True, MAX_REFERENCES + 1))
        result.update(scope="read_only_non_atomic_reconciliation", ledger_status="observed")
        print(json.dumps(result, sort_keys=True))
        # Even verified references are current observations, not proof that a
        # particular recorded COMMIT succeeded. Empty ledger is not an audit.
        return 0 if (bool(tracked) and result["reference_scan_complete"]
                     and set(result["count_by_status"]) == {"referenced_verified"}) else 2
    except Exception:
        print("Reconciliation failed; verify the local ledger, root and database", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
