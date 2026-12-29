"""Bounded original-byte comparison, never a factual/visual verdict."""
import hashlib
import re
from typing import Literal

from .evidence_storage import EvidenceStore

ImageIntegrity = Literal[
    "not_applicable", "unverified", "same_bytes", "different_bytes",
    "corrupt_bytes", "unavailable",
]


def compare_stored_image(store: EvidenceStore | None, *, storage_key: str,
                         recorded_sha256: str, upload_sha256: str | None) -> ImageIntegrity:
    """Check actual owner-scoped original bytes against persisted and upload hashes.

    The caller establishes row ownership and must supply the hash of an
    already validated upload. Different bytes cannot prove a different scene
    or image manipulation; we make no assertion about semantic truth.
    """
    if store is None or upload_sha256 is None:
        return "unverified"
    if not re.fullmatch(r"[0-9a-f]{64}", upload_sha256):
        return "unverified"
    if not re.fullmatch(r"[0-9a-f]{64}", recorded_sha256):
        return "corrupt_bytes"
    try:
        original = store.read(storage_key)
        if not original:
            return "corrupt_bytes"
        actual = hashlib.sha256(original).hexdigest()
    except FileNotFoundError:
        return "unavailable"
    except ValueError:
        return "corrupt_bytes"
    except OSError:
        return "unavailable"
    if actual != recorded_sha256:
        return "corrupt_bytes"
    return "same_bytes" if actual == upload_sha256 else "different_bytes"


def image_observations(snapshot) -> list[dict]:
    """Internal diagnostics only: never expose storage paths, bytes, or verdicts."""
    return [
        {"evidence_id": record.evidence_id, "source_id": record.source_id,
         "record_hash": record.record_hash, "source_hash": record.source_hash,
         "status": record.image_integrity}
        for record in snapshot if record.kind == "image"
    ]
