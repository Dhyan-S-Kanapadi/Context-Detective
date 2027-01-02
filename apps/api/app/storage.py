import hashlib
import os
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .image_formats import SUPPORTED_IMAGE_FORMATS, SUPPORTED_IMAGE_MEDIA

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_UPLOAD_PIXELS


async def save_upload(upload: UploadFile, directory: str) -> tuple[str, str, int, str]:
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f".{uuid.uuid4().hex}.tmp"
    digest = hashlib.sha256()
    size = 0
    try:
        with temporary.open("wb") as output:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, detail="image exceeds 10 MiB")
                digest.update(chunk)
                output.write(chunk)
        try:
            with Image.open(temporary, formats=SUPPORTED_IMAGE_FORMATS) as image:
                if image.width * image.height > MAX_UPLOAD_PIXELS:
                    raise HTTPException(413, detail="image exceeds 40 million pixels")
                image.verify()
                media_type = SUPPORTED_IMAGE_MEDIA.get(image.format)
        except Image.DecompressionBombError:
            raise HTTPException(413, detail="image exceeds 40 million pixels")
        except (UnidentifiedImageError, OSError, SyntaxError):
            media_type = None
        if media_type is None:
            raise HTTPException(415, detail="image must decode as PNG, JPEG, or WebP")
        key = f"original/{uuid.uuid4().hex}"
        destination = root / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, destination)
        return key, digest.hexdigest(), size, media_type
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def delete_upload(directory: str, key: str) -> None:
    (Path(directory).resolve() / key).unlink(missing_ok=True)
