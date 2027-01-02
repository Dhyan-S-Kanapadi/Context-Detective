"""Original-byte evidence storage with staged writes and explicit compensation."""
import hashlib
import json
import os
import stat
import uuid
from pathlib import Path
from PIL import Image, UnidentifiedImageError

from .image_formats import SUPPORTED_IMAGE_FORMATS, SUPPORTED_IMAGE_MEDIA

MAX_BYTES = 10 * 1024 * 1024


class EvidenceStore:
    def __init__(self, root: str, create: bool = True):
        self.root = Path(root).resolve()
        if create:
            (self.root / ".staging").mkdir(parents=True, exist_ok=True)

    def validate_import(self, source: Path, import_root: Path, kind: str) -> None:
        root = import_root.resolve()
        if source.is_absolute() or source.is_symlink():
            raise ValueError("absolute paths and symlinks are not accepted")
        resolved = (root / source).resolve()
        if root not in resolved.parents or not resolved.is_file():
            raise ValueError("source must stay under import root")
        if resolved.stat().st_size > MAX_BYTES:
            raise ValueError("evidence file exceeds 10 MiB")
        if kind == "text":
            try: resolved.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError as exc: raise ValueError("text must be UTF-8") from exc
        elif kind == "image":
            try:
                with Image.open(resolved, formats=SUPPORTED_IMAGE_FORMATS) as image:
                    if image.format not in SUPPORTED_IMAGE_MEDIA or image.width * image.height > 40_000_000:
                        raise ValueError("unsupported or excessive image")
                    image.verify()
            except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc: raise ValueError("invalid image") from exc
        else: raise ValueError("unsupported evidence type")

    def stage(self, source: Path) -> tuple[Path, str, int]:
        staged = self.root / ".staging" / f"{uuid.uuid4().hex}.part"
        digest, size = hashlib.sha256(), 0
        with source.open("rb") as incoming, staged.open("xb") as outgoing:
            while chunk := incoming.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    staged.unlink(missing_ok=True)
                    raise ValueError("evidence file exceeds 10 MiB")
                digest.update(chunk); outgoing.write(chunk)
        return staged, digest.hexdigest(), size

    def stage_bytes(self, data: bytes) -> tuple[Path, str, int]:
        if len(data) > MAX_BYTES:
            raise ValueError("evidence file exceeds 10 MiB")
        staged = self.root / ".staging" / f"{uuid.uuid4().hex}.part"
        try:
            with staged.open("xb") as outgoing:
                outgoing.write(data)
        except Exception:
            staged.unlink(missing_ok=True)
            raise
        return staged, hashlib.sha256(data).hexdigest(), len(data)

    def finalize(self, staged: Path, digest: str) -> str:
        key = f"original/{digest[:2]}/{uuid.uuid4().hex}"
        destination = self.root / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged, destination)
        return key

    def read(self, key: str) -> bytes:
        if not key.startswith("original/"):
            raise ValueError("invalid storage key")
        try:
            path = (self.root / key).resolve()
        except (RuntimeError, OSError) as exc:
            raise ValueError("invalid storage key") from exc
        if self.root not in path.parents:
            raise ValueError("invalid storage key")
        # Refuse directories, devices and oversized originals. O_NONBLOCK
        # avoids waiting on a replaced FIFO on supported platforms; the
        # descriptor is checked again after opening. Evidence storage is a
        # trusted local directory, not a sandbox for hostile local writers.
        if not path.is_file():
            raise FileNotFoundError("evidence original is unavailable")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("evidence original is not a regular file")
            if info.st_size > MAX_BYTES:
                raise ValueError("evidence file exceeds 10 MiB")
            data = source.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("evidence file exceeds 10 MiB")
            return data

    def compensate(self, key: str | None, staged: Path | None) -> None:
        if staged: staged.unlink(missing_ok=True)
        if key: (self.root / key).unlink(missing_ok=True)

    def record_reconciliation_needed(self, operation_id: str, keys, error_type: str) -> None:
        """Persist a non-transactional, content-free record for retained files."""
        record = {"operation_id": operation_id, "storage_keys": list(keys), "error_type": error_type}
        with (self.root / ".reconciliation-needed.jsonl").open("a", encoding="utf-8") as ledger:
            ledger.write(json.dumps(record, sort_keys=True) + "\n")
