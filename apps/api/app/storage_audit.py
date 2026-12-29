"""Bounded, read-only operator audit of database references and local originals.

No file is ever deleted or moved. Unreferenced candidates are observations,
not a deletion list: the filesystem and database do not share a transaction.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

from sqlalchemy import select, text

from .db import session_factory
from .models import EvidenceImage, EvidenceSource, UploadedAsset

MAX_BYTES = 10 * 1024 * 1024
MAX_REFERENCES = 10_000
MAX_ENTRIES = 20_000
MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_FINDINGS = 1000
HEX32 = re.compile(r"[0-9a-f]{32}")
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX2 = re.compile(r"[0-9a-f]{2}")


@dataclass(frozen=True)
class Reference:
    kind: str
    record_id: str
    key: str | None
    digest: str | None
    size: int | None = None


def valid_key(key, evidence):
    if not isinstance(key, str):
        return False
    parts = key.split("/")
    if evidence:
        return (len(parts) == 3 and parts[0] == "original"
                and HEX2.fullmatch(parts[1]) is not None and HEX32.fullmatch(parts[2]) is not None)
    return len(parts) == 2 and parts[0] == "original" and HEX32.fullmatch(parts[1]) is not None


def safe_root(value):
    path = Path(value)
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError("storage root must be an existing regular directory")
    return path.resolve()


@dataclass
class Budget:
    references: int = MAX_REFERENCES
    entries: int = MAX_ENTRIES
    bytes: int = MAX_TOTAL_BYTES


def inspect_original(root, ref, evidence, budget):
    if ref.key is None and ref.digest is None and ref.kind == "article":
        return "unrecorded"
    if (not valid_key(ref.key, evidence) or not isinstance(ref.digest, str)
            or not HEX64.fullmatch(ref.digest)
            or (evidence and ref.key.split("/")[1] != ref.digest[:2])
            or (ref.size is not None and (type(ref.size) is not int or ref.size <= 0 or ref.size > MAX_BYTES))):
        return "invalid_reference"
    # Check each component without following static symlinks or special files.
    # The root must be trusted and quiescent; this is not a sandbox for a
    # malicious concurrent local writer. Check the final descriptor again.
    path = root
    try:
        parts = ref.key.split("/")
        for index, part in enumerate(parts):
            path = path / part
            info = path.lstat()
            if index < len(parts)-1:
                if not stat.S_ISDIR(info.st_mode):
                    return "unsafe_path"
            elif not stat.S_ISREG(info.st_mode):
                return "unsafe_path"
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(path, flags), "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                return "unsafe_path"
            if info.st_size > MAX_BYTES:
                return "oversized"
            if info.st_size <= 0:
                return "empty"
            if info.st_size > budget.bytes:
                return "byte_budget_exhausted"
            digest = hashlib.sha256()
            size = 0
            while True:
                remaining = min(MAX_BYTES+1-size, budget.bytes)
                if remaining <= 0:
                    # A file exactly at the budget may be checked from fstat;
                    # do not assume EOF after a concurrent change.
                    if size == info.st_size and os.fstat(source.fileno()).st_size == size:
                        break
                    return "byte_budget_exhausted"
                chunk = source.read(min(1024*1024, remaining))
                if not chunk:
                    break
                size += len(chunk)
                budget.bytes -= len(chunk)
                if size > MAX_BYTES:
                    return "oversized"
                digest.update(chunk)
            after = os.fstat(source.fileno())
            if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (info.st_size, info.st_mtime_ns, info.st_ctime_ns):
                return "changed_during_read"
            if ref.size is not None and size != ref.size:
                return "size_mismatch"
            if digest.hexdigest() != ref.digest:
                return "hash_mismatch"
            return "verified"
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unreadable"


def audit_root(root, references, *, evidence=False, budget=None):
    root = safe_root(root)
    budget = budget or Budget()
    counts = Counter()
    findings = []
    referenced_keys = set()
    truncated = False
    ambiguous_reference = False

    def note(status, kind, key=None, record_id=None):
        counts[status] += 1
        if status == "verified":
            return
        if len(findings) < MAX_FINDINGS:
            item = {"status": status, "kind": kind}
            if key is not None and valid_key(key, evidence):
                item["storage_key"] = key
            if record_id is not None:
                item["record_id"] = record_id
            findings.append(item)

    for ref in references:
        if budget.references <= 0:
            truncated = True
            break
        budget.references -= 1
        if valid_key(ref.key, evidence):
            referenced_keys.add(ref.key)
        elif ref.key is not None:
            # A malformed legacy path could alias an existing original.
            # Suppress orphan conclusions for the entire root.
            ambiguous_reference = True
        status = inspect_original(root, ref, evidence, budget)
        note(status, ref.kind, ref.key, ref.record_id)
        if status == "byte_budget_exhausted":
            truncated = True
    # Never infer unreferenced status if the DB reference list was incomplete.
    complete_refs = not truncated and not ambiguous_reference
    entries_truncated = False

    def entries(directory):
        nonlocal entries_truncated
        try:
            if not stat.S_ISDIR(directory.lstat().st_mode):
                note("unsafe_path", "directory")
                return
            with os.scandir(directory) as listing:
                for entry in listing:
                    if budget.entries <= 0:
                        entries_truncated = True
                        return
                    budget.entries -= 1
                    yield entry
        except FileNotFoundError:
            return
        except OSError:
            note("unreadable", "directory")
            entries_truncated = True

    def original(entry, key):
        if not valid_key(key, evidence):
            note("unexpected_entry", "original")
        elif not entry.is_file(follow_symlinks=False):
            note("unsafe_path", "original", key)
        elif complete_refs and key not in referenced_keys:
            note("unreferenced_candidate", "original", key)

    for entry in entries(root / "original"):
        if evidence:
            if not HEX2.fullmatch(entry.name) or not entry.is_dir(follow_symlinks=False):
                note("unexpected_entry", "original")
                continue
            for child in entries(root / "original" / entry.name):
                original(child, f"original/{entry.name}/{child.name}")
        else:
            original(entry, f"original/{entry.name}")
    # Only known staging locations and names, never arbitrary recursive scans.
    for entry in entries(root / ".staging" if evidence else root):
        pattern = r"[0-9a-f]{32}\.part" if evidence else r"\.[0-9a-f]{32}\.tmp"
        if re.fullmatch(pattern, entry.name):
            note("staged_candidate" if entry.is_file(follow_symlinks=False) else "unsafe_path", "staging")
    return {"counts": dict(counts), "findings": findings,
            "findings_truncated": sum(v for k,v in counts.items() if k != "verified") > len(findings),
            "scan_incomplete": truncated or entries_truncated,
            "unreferenced_candidates_suppressed": not complete_refs,
            "deletion_authorized": False}


def reference_rows(session, evidence, limit):
    # Explicit projection: no claims, captions, owner identities or private
    # article content. Limit at the DB, not after materializing every record.
    if not evidence:
        query = select(UploadedAsset.id, UploadedAsset.storage_key, UploadedAsset.sha256, UploadedAsset.byte_size)
        for id_, key, digest, size in session.execute(query.order_by(UploadedAsset.id).limit(limit)):
            yield Reference("upload", str(id_), key, digest, size)
        return
    images = select(EvidenceImage.id, EvidenceImage.storage_key, EvidenceImage.content_hash)
    count = 0
    for id_, key, digest in session.execute(images.order_by(EvidenceImage.id).limit(limit)):
        count += 1
        yield Reference("image", str(id_), key, digest)
    if count >= limit:
        return
    articles = select(EvidenceSource.id, EvidenceSource.provenance["article_storage_key"].as_string(),
                      EvidenceSource.provenance["article_sha256"].as_string())
    for id_, key, digest in session.execute(articles.order_by(EvidenceSource.id).limit(limit-count)):
        yield Reference("article", str(id_), key, digest)


def main(argv=None, factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--upload-root")
    parser.add_argument("--evidence-root")
    args = parser.parse_args(argv)
    try:
        if not args.database_url or not (args.upload_root or args.evidence_root):
            raise ValueError("explicit root and database required")
        roots = {}
        if args.upload_root:
            roots["uploads"] = safe_root(args.upload_root)
        if args.evidence_root:
            roots["evidence"] = safe_root(args.evidence_root)
        if len(roots) == 2 and (roots["uploads"] == roots["evidence"] or
                roots["uploads"] in roots["evidence"].parents or roots["evidence"] in roots["uploads"].parents):
            raise ValueError("storage roots must be separate")
        result = {}
        factory = factory or session_factory(args.database_url)
        with factory() as session:
            session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
            for kind, root in roots.items():
                evidence = kind == "evidence"
                result[kind] = audit_root(root, reference_rows(session, evidence, MAX_REFERENCES+1),
                                          evidence=evidence)
        print(json.dumps({"scope": "read_only_non_atomic_storage_observations", "roots": result}, sort_keys=True))
        return 0 if all(not row["scan_incomplete"] and set(row["counts"]) <= {"verified"}
                        for row in result.values()) else 2
    except Exception:
        print("Storage audit failed; verify explicitly supplied local roots and database", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
