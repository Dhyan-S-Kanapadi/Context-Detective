import hashlib
import io

from PIL import Image
import pytest

from app.evidence_storage import EvidenceStore
from app.image_provenance import compare_stored_image
from app.models import EvidenceImage
from app.verification import build_context_report_snapshot
from test_verification import candidate, session  # SQLite relational fixture


def png(color):
    stream = io.BytesIO()
    Image.new("RGB", (3, 3), color).save(stream, format="PNG")
    return stream.getvalue()


def write_original(store, data):
    staged, digest, _ = store.stage_bytes(data)
    return store.finalize(staged, digest), digest


@pytest.mark.parametrize("case,expected", [
    ("same", "same_bytes"), ("different", "different_bytes"),
    ("forged_digest", "corrupt_bytes"), ("tampered", "corrupt_bytes"),
    ("missing", "unavailable"), ("no_store", "unverified"),
    ("untrusted_path", "corrupt_bytes"), ("empty", "corrupt_bytes"),
])
def test_original_bytes_not_metadata_determine_match(tmp_path, case, expected):
    store = EvidenceStore(str(tmp_path / "evidence"))
    original = png("blue")
    upload_sha = hashlib.sha256(original).hexdigest()
    data = png("red") if case in {"different", "forged_digest"} else b"" if case == "empty" else original
    key, digest = write_original(store, data)
    if case == "forged_digest":
        digest = upload_sha
    if case == "tampered":
        (store.root / key).write_bytes(png("red"))
    if case == "missing":
        (store.root / key).unlink()
    if case == "untrusted_path":
        key = "original/../../../outside.png"
    result = compare_stored_image(None if case == "no_store" else store,
                                  storage_key=key, recorded_sha256=digest, upload_sha256=upload_sha)
    assert result == expected


def test_bounded_store_read_fails_if_original_grows(tmp_path, monkeypatch):
    import app.evidence_storage as storage
    store = EvidenceStore(str(tmp_path / "evidence"))
    key, digest = write_original(store, png("blue"))
    monkeypatch.setattr(storage, "MAX_BYTES", 20)
    with pytest.raises(ValueError, match="exceeds"):
        store.read(key)
    assert compare_stored_image(store, storage_key=key,
                                recorded_sha256=digest, upload_sha256=digest) == "corrupt_bytes"


def test_captionless_match_is_internal_not_public_quote(session, tmp_path):
    store = EvidenceStore(str(tmp_path / "evidence"))
    key, digest = write_original(store, png("blue"))
    hit = candidate(session, kind="image", text=None)
    row = session.get(EvidenceImage, hit.image_id)
    row.storage_key, row.content_hash = key, digest
    report, snapshot = build_context_report_snapshot(
        session, owner_scope="owner", hits=[hit], evidence_store=store, upload_sha256=digest)
    assert report["verdict"] == "insufficient_evidence" and report["evidence"] == []
    assert snapshot[0].image_integrity == "same_bytes"
    assert snapshot[0].excerpt == ""
    assert any("lack a citable caption" in item for item in report["limitations"])


def test_cross_owner_original_is_not_read(session, tmp_path):
    store = EvidenceStore(str(tmp_path / "evidence"))
    key, digest = write_original(store, png("blue"))
    visible = candidate(session, kind="image", visibility="private", owner="owner")
    other = candidate(session, kind="image", visibility="private", owner="other")
    for hit in (visible, other):
        row = session.get(EvidenceImage, hit.image_id)
        row.storage_key, row.content_hash = key, digest

    class RecordingStore:
        def __init__(self):
            self.reads = 0
        def read(self, key):
            self.reads += 1
            return store.read(key)

    recording = RecordingStore()
    report, snapshot = build_context_report_snapshot(session, owner_scope="owner",
        hits=[other, visible], evidence_store=recording, upload_sha256=digest)
    assert recording.reads == 1
    assert [item.evidence_id for item in snapshot] == [str(visible.image_id)]
    assert str(other.image_id) not in str(report)
