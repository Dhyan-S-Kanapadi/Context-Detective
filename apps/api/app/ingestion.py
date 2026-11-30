"""Safe local manifest parsing; callers persist only validated records."""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class ManifestRecord:
    source_url: str
    title: str
    article_text: str
    image_path: Path | None
    visibility: str = "curated"
    owner_scope: str | None = None

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.source_url}\0{self.title}\0{self.article_text}".encode()).hexdigest()


def parse_manifest_record(raw: dict, manifest_directory: Path) -> ManifestRecord:
    required = ("source_url", "title", "article_text")
    if any(not isinstance(raw.get(key), str) or not raw[key].strip() for key in required):
        raise ValueError("manifest requires non-empty source_url, title, and article_text")
    parsed = urlparse(raw["source_url"])
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("source_url must be an HTTP(S) URL")
    visibility = raw.get("visibility", "curated")
    if visibility not in {"curated", "private"}:
        raise ValueError("visibility must be curated or private")
    image_path = None
    if raw.get("image_path") is not None:
        candidate = (manifest_directory / raw["image_path"]).resolve()
        if manifest_directory.resolve() not in candidate.parents or not candidate.is_file():
            raise ValueError("image_path must name an existing file under the manifest directory")
        image_path = candidate
    return ManifestRecord(raw["source_url"], raw["title"], raw["article_text"], image_path, visibility, raw.get("owner_scope"))
