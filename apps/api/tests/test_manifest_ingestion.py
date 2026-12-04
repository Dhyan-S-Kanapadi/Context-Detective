import json
from pathlib import Path

import pytest
from PIL import Image

from app.ingestion import main, prepare_manifest
from app.evidence_storage import EvidenceStore


def _manifest(root: Path, caption="synthetic") -> Path:
    (root / "article.txt").write_text("Synthetic local article evidence.", encoding="utf-8")
    Image.new("RGB", (2, 2), "red").save(root / "image.png")
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "records": [{"source_identity": "sample-1", "source_url": "https://example.test/sample", "title": "Synthetic sample", "article_path": "article.txt", "images": [{"path": "image.png", "caption": caption}], "provenance": {"kind": "synthetic"}}]}), encoding="utf-8")
    return manifest


def test_manifest_rejects_unknown_fields_and_path_escape(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    raw = json.loads(manifest.read_text()); raw["records"][0]["unexpected"] = True
    manifest.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields"):
        prepare_manifest(manifest, tmp_path, EvidenceStore(str(tmp_path / "store"), create=False))
    raw["records"][0].pop("unexpected"); raw["records"][0]["article_path"] = "../outside.txt"
    manifest.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="under import root"):
        prepare_manifest(manifest, tmp_path, EvidenceStore(str(tmp_path / "store"), create=False))


def test_dry_run_has_no_storage_side_effects_and_fingerprint_tracks_caption(tmp_path: Path, capsys) -> None:
    manifest = _manifest(tmp_path, "first")
    store_root = tmp_path / "store"
    first = prepare_manifest(manifest, tmp_path, EvidenceStore(str(store_root), create=False))[0]
    assert main(["--manifest", str(manifest), "--import-root", str(tmp_path), "--storage-root", str(store_root), "--visibility", "public", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out) == {"dry_run": True, "validated": 1}
    assert not store_root.exists()
    manifest = _manifest(tmp_path, "changed caption")
    second = prepare_manifest(manifest, tmp_path, EvidenceStore(str(store_root), create=False))[0]
    assert first.fingerprint != second.fingerprint


def test_cli_requires_trusted_visibility_owner(tmp_path: Path, capsys) -> None:
    manifest = _manifest(tmp_path)
    assert main(["--manifest", str(manifest), "--import-root", str(tmp_path), "--storage-root", str(tmp_path / "store"), "--visibility", "private", "--dry-run"]) == 2
    assert "require --owner" in capsys.readouterr().err
