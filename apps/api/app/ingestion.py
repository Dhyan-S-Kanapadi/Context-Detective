"""Local-only, versioned manifest ingestion for original evidence bytes."""
import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image
from sqlalchemy import select

from .db import session_factory
from .evidence_repository import SourceInput, UncertainCommitError, commit_with_finalized_files, create_source_with_records
from .evidence_storage import MAX_BYTES, EvidenceStore
from .image_formats import SUPPORTED_IMAGE_FORMATS, SUPPORTED_IMAGE_MEDIA
from .models import EvidenceSource

SCHEMA_VERSION = 1
CHUNKING_VERSION = "manifest-char-1000-v1"
CHUNK_SIZE = 1000
MAX_RECORDS = 100
MAX_IMAGES_PER_RECORD = 20


@dataclass(frozen=True)
class ImageInput:
    path: Path
    caption: str | None
    digest: str
    mime_type: str
    width: int
    height: int


@dataclass(frozen=True)
class PreparedRecord:
    source_identity: str
    source_url: str
    title: str
    article_path: Path
    article_text: str
    article_digest: str
    images: tuple[ImageInput, ...]
    publication_at: datetime | None
    event_at: datetime | None
    provenance: dict | None
    license_metadata: dict | None
    fingerprint: str


@dataclass
class IngestSummary:
    created: int = 0
    updated: int = 0
    unchanged: int = 0
    failed: int = 0
    uncertain: int = 0
    errors: list[str] | None = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


def _bounded_bytes(path: Path) -> bytes:
    chunks, size = [], 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError("evidence file exceeds 10 MiB")
            chunks.append(chunk)
    return b"".join(chunks)


def _timestamp(value, field: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed


def _require_fields(raw: dict, allowed: set[str], required: set[str], label: str) -> None:
    unknown, missing = set(raw) - allowed, required - set(raw)
    if unknown:
        raise ValueError(f"{label} has unknown fields: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"{label} is missing fields: {', '.join(sorted(missing))}")


def _validated_path(value, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute():
        raise ValueError(f"{field} must be relative")
    return path


def _image_details(path: Path) -> tuple[str, int, int]:
    with Image.open(path, formats=SUPPORTED_IMAGE_FORMATS) as image:
        return SUPPORTED_IMAGE_MEDIA[image.format], image.width, image.height


def _fingerprint(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def parse_manifest_record(raw: dict, manifest_directory: Path):
    """Legacy path-boundary helper retained for callers of the old parser."""
    image_path = raw.get("image_path")
    if image_path is not None:
        candidate = _validated_path(image_path, "image_path")
        resolved = (manifest_directory.resolve() / candidate).resolve()
        if manifest_directory.resolve() not in resolved.parents or not resolved.is_file():
            raise ValueError("image_path must name an existing file under the manifest directory")
    return raw


def prepare_manifest(manifest_path: Path, import_root: Path, store: EvidenceStore) -> list[PreparedRecord]:
    """Validate the complete manifest before any staging or database writes."""
    try:
        raw = json.loads(_bounded_bytes(manifest_path).decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid manifest: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("manifest must be a JSON object")
    _require_fields(raw, {"schema_version", "records"}, {"schema_version", "records"}, "manifest")
    if raw["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    if not isinstance(raw["records"], list) or not raw["records"] or len(raw["records"]) > MAX_RECORDS:
        raise ValueError(f"records must contain 1 to {MAX_RECORDS} entries")

    prepared = []
    for index, item in enumerate(raw["records"]):
        label = f"records[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label} must be an object")
        _require_fields(item, {"source_identity", "source_url", "title", "article_path", "images", "publication_at", "event_at", "provenance", "license_metadata"}, {"source_identity", "source_url", "title", "article_path"}, label)
        identity, url, title = item["source_identity"], item["source_url"], item["title"]
        if not all(isinstance(value, str) and value.strip() for value in (identity, url, title)) or len(identity) > 64:
            raise ValueError(f"{label} requires non-empty source_identity (at most 64 chars), source_url, and title")
        parsed_url = urlparse(url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError(f"{label}.source_url must be an HTTP(S) URL")
        if item.get("provenance") is not None and not isinstance(item["provenance"], dict):
            raise ValueError(f"{label}.provenance must be an object")
        if item.get("license_metadata") is not None and not isinstance(item["license_metadata"], dict):
            raise ValueError(f"{label}.license_metadata must be an object")
        article_path = _validated_path(item["article_path"], f"{label}.article_path")
        store.validate_import(article_path, import_root, "text")
        article_full_path = (import_root.resolve() / article_path).resolve()
        article_bytes = _bounded_bytes(article_full_path)
        article_text = article_bytes.decode("utf-8-sig")
        if not article_text.strip():
            raise ValueError(f"{label}.article_path must not be empty")
        images = item.get("images", [])
        if not isinstance(images, list) or len(images) > MAX_IMAGES_PER_RECORD:
            raise ValueError(f"{label}.images must contain at most {MAX_IMAGES_PER_RECORD} entries")
        prepared_images = []
        for image_index, image in enumerate(images):
            image_label = f"{label}.images[{image_index}]"
            if not isinstance(image, dict):
                raise ValueError(f"{image_label} must be an object")
            _require_fields(image, {"path", "caption"}, {"path"}, image_label)
            if image.get("caption") is not None and not isinstance(image["caption"], str):
                raise ValueError(f"{image_label}.caption must be a string")
            image_path = _validated_path(image["path"], f"{image_label}.path")
            store.validate_import(image_path, import_root, "image")
            full_path = (import_root.resolve() / image_path).resolve()
            mime_type, width, height = _image_details(full_path)
            prepared_images.append(ImageInput(image_path, image.get("caption"), hashlib.sha256(_bounded_bytes(full_path)).hexdigest(), mime_type, width, height))
        publication_at, event_at = _timestamp(item.get("publication_at"), f"{label}.publication_at"), _timestamp(item.get("event_at"), f"{label}.event_at")
        article_digest = hashlib.sha256(article_bytes).hexdigest()
        fingerprint = _fingerprint({"source_identity": identity, "source_url": url, "title": title, "article_sha256": article_digest, "images": [{"sha256": image.digest, "caption": image.caption} for image in prepared_images], "publication_at": item.get("publication_at"), "event_at": item.get("event_at"), "provenance": item.get("provenance"), "license_metadata": item.get("license_metadata"), "chunking_version": CHUNKING_VERSION})
        prepared.append(PreparedRecord(identity, url, title, article_full_path, article_text, article_digest, tuple(prepared_images), publication_at, event_at, item.get("provenance"), item.get("license_metadata"), fingerprint))
    return prepared


def chunk_article(text: str) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks


def _existing_source(session, record: PreparedRecord, visibility: str, owner_scope: str | None):
    return session.execute(select(EvidenceSource).where(EvidenceSource.owner_scope == owner_scope, EvidenceSource.visibility == visibility, EvidenceSource.source_identity == record.source_identity)).scalar_one_or_none()


def ingest_records(records: list[PreparedRecord], factory, store: EvidenceStore, import_root: Path, visibility: str, owner_scope: str | None) -> IngestSummary:
    if visibility not in {"public", "private"}:
        raise ValueError("visibility must be public or private")
    if visibility == "private" and not owner_scope:
        raise ValueError("private imports require --owner")
    summary = IngestSummary()
    for record in records:
        with factory() as session:
            existing = _existing_source(session, record, visibility, owner_scope)
            if existing and existing.content_hash == record.fingerprint:
                summary.unchanged += 1
                continue
        finalized, staged = [], []
        try:
            staged_article, digest, _ = store.stage(record.article_path)
            staged.append(staged_article)
            if digest != record.article_digest:
                raise ValueError("article changed after validation")
            article_key = store.finalize(staged_article, digest); staged.remove(staged_article); finalized.append(article_key)
            image_rows = []
            for image in record.images:
                staged_image, digest, _ = store.stage(import_root / image.path)
                staged.append(staged_image)
                if digest != image.digest:
                    raise ValueError("image changed after validation")
                key = store.finalize(staged_image, digest); staged.remove(staged_image); finalized.append(key)
                image_rows.append((key, digest, image.mime_type, image.width, image.height, image.caption))
            provenance = dict(record.provenance or {})
            provenance.update({"article_storage_key": article_key, "article_sha256": record.article_digest})
            source_input = SourceInput(record.source_url, record.title, record.fingerprint, visibility, owner_scope, record.source_identity, record.publication_at, record.event_at, record.license_metadata, provenance)
            passages = [(position, text, hashlib.sha256(text.encode("utf-8")).hexdigest(), CHUNKING_VERSION) for position, text in enumerate(chunk_article(record.article_text))]
            with factory() as session:
                _, action = commit_with_finalized_files(session, store, finalized, lambda: create_source_with_records(session, source_input, passages, image_rows))
            setattr(summary, action, getattr(summary, action) + 1)
        except UncertainCommitError as exc:
            summary.uncertain += 1; summary.errors.append(f"{record.source_identity}: uncertain commit ({exc})")
            break
        except Exception as exc:
            for path in staged:
                store.compensate(None, path)
            for key in finalized:
                try: store.compensate(key, None)
                except Exception: pass
            summary.failed += 1; summary.errors.append(f"{record.source_identity}: {exc}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Import a versioned local Context Detective evidence manifest.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--import-root", required=True, type=Path)
    parser.add_argument("--storage-root", required=True, type=Path)
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--visibility", required=True, choices=("public", "private"))
    parser.add_argument("--owner")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.visibility == "private" and not args.owner:
            raise ValueError("private imports require --owner")
        store = EvidenceStore(str(args.storage_root), create=not args.dry_run)
        records = prepare_manifest(args.manifest, args.import_root, store)
        if args.dry_run:
            print(json.dumps({"validated": len(records), "dry_run": True}))
            return 0
        if not args.database_url:
            raise ValueError("--database-url or DATABASE_URL is required unless --dry-run is used")
        summary = ingest_records(records, session_factory(args.database_url), store, args.import_root, args.visibility, args.owner)
        print(json.dumps(summary.__dict__, sort_keys=True))
        return 1 if summary.failed or summary.uncertain else 0
    except ValueError as exc:
        print(f"ingestion error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
