import hashlib
from pathlib import Path

from app.evidence_storage import EvidenceStore


def test_original_bytes_survive_staging_and_finalization(tmp_path: Path) -> None:
    source = tmp_path / "input.bin"; source.write_bytes(b"synthetic original bytes")
    store = EvidenceStore(str(tmp_path / "store"))
    staged, digest, _ = store.stage(source)
    key = store.finalize(staged, digest)
    assert store.read(key) == source.read_bytes()
    assert digest == hashlib.sha256(store.read(key)).hexdigest()
