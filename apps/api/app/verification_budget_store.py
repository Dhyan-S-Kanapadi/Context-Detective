"""Local durable public-pilot budget journal, not vendor billing enforcement.

SQLite on a private local disk, FULL synchronous transaction commits before
dispatch. A pending reservation after a crash blocks every further attempt;
there is deliberately no release/retry/reconciliation override. This is
not a multi-host production quota, and no provider is contacted here.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat

from .verification_cost import (
    RATES, RATE_DATE, MAX_TOKENS, MAX_CASES, NANODOLLARS_PER_USD,
    _positive_int, _tokens,
)

SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE pilot (
    id INTEGER PRIMARY KEY CHECK(id=1),
    pilot_sha TEXT NOT NULL,
    rate_sha TEXT NOT NULL,
    budget INTEGER NOT NULL CHECK(budget > 0),
    max_attempts INTEGER NOT NULL CHECK(max_attempts > 0),
    halted INTEGER NOT NULL DEFAULT 0 CHECK(halted IN (0,1))
);
CREATE TABLE attempts (
    attempt_id INTEGER PRIMARY KEY,
    request_sha TEXT NOT NULL UNIQUE,
    nonce TEXT NOT NULL UNIQUE,
    model TEXT NOT NULL,
    max_input INTEGER NOT NULL,
    max_output INTEGER NOT NULL,
    input_rate INTEGER NOT NULL,
    output_rate INTEGER NOT NULL,
    reserved INTEGER NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('pending','uncertain','settled')),
    input_tokens INTEGER,
    output_tokens INTEGER,
    actual INTEGER,
    CHECK((state='settled' AND input_tokens IS NOT NULL AND output_tokens IS NOT NULL AND actual IS NOT NULL)
       OR (state IN ('pending','uncertain') AND input_tokens IS NULL AND output_tokens IS NULL AND actual IS NULL))
);
CREATE UNIQUE INDEX single_pending_attempt ON attempts((1))
WHERE state IN ('pending','uncertain');
"""


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("invalid digest")
    return value


def _rate_sha():
    records = [(m, r.input_nusd, r.output_nusd, r.source) for m, r in sorted(RATES.items())]
    return hashlib.sha256(json.dumps([RATE_DATE, records], separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class DurableReservation:
    attempt_id: int
    request_sha: str
    nonce: str
    model: str
    max_input: int
    max_output: int
    amount: int


class DurableBudgetStore:
    """One explicit ledger per pilot, with global serialization and no reset.

    A caller must keep the same protected file for the entire authorized
    pilot; a deleted/replaced journal or a second file is not prevented by
    this library. No credentials, request text, model text or quotes stored.
    """
    def __init__(self, path, pilot_sha):
        self.path = Path(path).absolute()
        self.pilot_sha = _digest(pilot_sha)
        self._halted_locally = False
        with self._transaction() as conn:
            self._configuration(conn)

    @classmethod
    def create(cls, path, pilot_sha, budget_nusd, max_attempts):
        path = Path(path).absolute()
        _digest(pilot_sha)
        _positive_int(budget_nusd, 10_000 * NANODOLLARS_PER_USD)
        _positive_int(max_attempts, MAX_CASES)
        cls._private_parent(path)
        # Never recreate or truncate an existing ledger.
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        conn = sqlite3.connect(path, isolation_level=None, timeout=3)
        try:
            conn.execute("PRAGMA synchronous=FULL")
            conn.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
            conn.execute("INSERT INTO pilot VALUES (1,?,?,?,?,0)",
                         (pilot_sha, _rate_sha(), budget_nusd, max_attempts))
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            conn.commit()
        finally:
            conn.close()
        # A failed/incomplete creation deliberately leaves the file behind.
        # The caller cannot silently start an empty ledger on recovery.
        return cls(path, pilot_sha)

    @staticmethod
    def _private_parent(path):
        parent = path.parent
        mode = parent.stat().st_mode
        if not stat.S_ISDIR(mode) or mode & 0o077 or parent.is_symlink():
            raise ValueError("ledger requires private local directory (0700)")

    @contextmanager
    def _transaction(self):
        self._private_parent(self.path)
        info = self.path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_nlink != 1:
            raise ValueError("ledger requires private single-link regular file")
        # Explicit mode=rw means absent ledger never becomes a new budget.
        conn = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, isolation_level=None, timeout=3)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _configuration(self, conn):
        if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise ValueError("invalid ledger version")
        row = conn.execute("SELECT * FROM pilot WHERE id=1").fetchone()
        if row is None or row["pilot_sha"] != self.pilot_sha or row["rate_sha"] != _rate_sha():
            raise ValueError("ledger pilot or pricing snapshot mismatch")
        return row

    @staticmethod
    def _totals(conn):
        return conn.execute(
            "SELECT COUNT(*) AS attempts, COALESCE(SUM(actual),0) AS spent, "
            "COALESCE(SUM(CASE WHEN state!='settled' THEN reserved ELSE 0 END),0) AS reserved, "
            "COALESCE(SUM(state!='settled'),0) AS pending FROM attempts"
        ).fetchone()

    def snapshot(self):
        with self._transaction() as conn:
            c = self._configuration(conn)
            t = self._totals(conn)
            return {"budget": c["budget"], "max_attempts": c["max_attempts"],
                    "attempts": t["attempts"], "spent": t["spent"], "reserved": t["reserved"],
                    "halted": bool(c["halted"] or self._halted_locally),
                    "blocked_pending": bool(t["pending"])}

    @property
    def halted(self):
        return self.snapshot()["halted"]

    def reserve(self, model, max_input, max_output, *, request_sha):
        _digest(request_sha)
        _positive_int(max_input, MAX_TOKENS)
        _positive_int(max_output, MAX_TOKENS)
        if model not in RATES:
            raise ValueError("unknown pricing model")
        rate = RATES[model]
        amount = rate.cost(max_input, max_output)
        nonce = secrets.token_hex(32)
        try:
            with self._transaction() as conn:
                c = self._configuration(conn)
                t = self._totals(conn)
                if c["halted"] or self._halted_locally or t["pending"] or t["attempts"] >= c["max_attempts"]:
                    raise ValueError("ledger stopped or unresolved attempt")
                if t["spent"] + amount > c["budget"]:
                    raise ValueError("estimated budget exhausted")
                if conn.execute("SELECT 1 FROM attempts WHERE request_sha=?", (request_sha,)).fetchone():
                    raise ValueError("duplicate request refused")
                cursor = conn.execute(
                    "INSERT INTO attempts(request_sha,nonce,model,max_input,max_output,input_rate,"
                    "output_rate,reserved,state) VALUES (?,?,?,?,?,?,?,?,'pending')",
                    (request_sha, nonce, model, max_input, max_output, rate.input_nusd, rate.output_nusd, amount),
                )
                reservation = DurableReservation(cursor.lastrowid, request_sha, nonce, model, max_input, max_output, amount)
            # Return authorization token only after successful commit. If
            # acknowledgement is lost, no dispatch and persisted pending still blocks.
            return reservation
        except sqlite3.Error:
            self._halted_locally = True
            raise ValueError("ledger unavailable; do not dispatch") from None

    @staticmethod
    def _matching(conn, reservation):
        if not isinstance(reservation, DurableReservation):
            raise ValueError("invalid reservation")
        row = conn.execute("SELECT * FROM attempts WHERE attempt_id=?", (reservation.attempt_id,)).fetchone()
        if row is None or row["state"] != "pending" or any(
            row[column] != getattr(reservation, attr) for column, attr in (
                ("request_sha","request_sha"), ("nonce","nonce"), ("model","model"),
                ("max_input","max_input"), ("max_output","max_output"), ("reserved","amount")
            )
        ):
            raise ValueError("not the active reservation")
        return row

    def settle(self, reservation, input_tokens, output_tokens):
        try:
            _tokens(input_tokens)
            _tokens(output_tokens)
        except ValueError:
            self.uncertain(reservation)
            raise
        try:
            with self._transaction() as conn:
                c = self._configuration(conn)
                row = self._matching(conn, reservation)
                actual = row["input_rate"] * input_tokens + row["output_rate"] * output_tokens
                conn.execute(
                    "UPDATE attempts SET state='settled', input_tokens=?,output_tokens=?,actual=? WHERE attempt_id=?",
                    (input_tokens, output_tokens, actual, row["attempt_id"]),
                )
                if (input_tokens > row["max_input"] or output_tokens > row["max_output"]
                        or self._totals(conn)["spent"] > c["budget"]):
                    conn.execute("UPDATE pilot SET halted=1 WHERE id=1")
            return actual
        except sqlite3.Error:
            self._halted_locally = True
            raise ValueError("ledger settlement unavailable; do not dispatch") from None

    def uncertain(self, reservation):
        try:
            with self._transaction() as conn:
                self._configuration(conn)
                row = self._matching(conn, reservation)
                conn.execute("UPDATE attempts SET state='uncertain' WHERE attempt_id=?", (row["attempt_id"],))
                conn.execute("UPDATE pilot SET halted=1 WHERE id=1")
        except sqlite3.Error:
            self._halted_locally = True
            raise ValueError("ledger uncertain; do not dispatch") from None
