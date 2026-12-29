"""Explicit, hash-pinned local model provisioning; stdlib only.

Run this file with --download for the initial public artifact download.
Without that flag it only verifies already installed local assets.
"""
import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

CLIP_MODEL = "sentence-transformers/clip-ViT-B-32"
CLIP_REVISION = "afe976e3f4ea04b633edb0089a7e5088ddbe9212"
CLIP_SNAPSHOT = "models--sentence-transformers--clip-ViT-B-32/snapshots/afe976e3f4ea04b633edb0089a7e5088ddbe9212"
CLIP_FILES = {
    "0_CLIPModel/config.json": (4025, "f77ab2f54a03090c5dcac397670c254c39cd7a311611cafb5a79de3b07cd13ff"),
    "0_CLIPModel/merges.txt": (524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    "0_CLIPModel/preprocessor_config.json": (316, "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd"),
    "0_CLIPModel/pytorch_model.bin": (605266175, "a62934cf6216e42859223aed2df08b4f1bd0042cb31be80d2db5cd54f71c0d16"),
    "0_CLIPModel/special_tokens_map.json": (389, "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf"),
    "0_CLIPModel/tokenizer_config.json": (1015, "c1b654c8f65282c4a3a9f6ab42ea41e940de0fe12e06a38fdd86534e889fa88e"),
    "0_CLIPModel/vocab.json": (961143, "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69"),
    "config_sentence_transformers.json": (116, "7ce74d59a1f531a538d4daf3df7058d4a6ab724768da0929a38deabe90fabd3b"),
    "modules.json": (122, "c05ee467d00d460b77a264597d9af76121e3e87300ae0777f3c8fdb9babaaa79"),
}
NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
NLI_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
NLI_MODEL_FILE = "onnx/model_quint8_avx2.onnx"
NLI_MODEL_SHA256 = "21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337"
NLI_FILES = {
    "config.json": ("8d9f07bf7ba54a6fc3b1962483056f94c39dcf188db4cf61843e1c88f94b2342", 64_000),
    "tokenizer.json": ("5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964", 16_000_000),
    NLI_MODEL_FILE: (NLI_MODEL_SHA256, 87_377_068),
}

@dataclass(frozen=True)
class Asset:
    path: str
    model: str
    revision: str
    filename: str
    sha256: str
    maximum_bytes: int
    exact_bytes: int | None = None

    @property
    def url(self):
        return f"https://huggingface.co/{self.model}/resolve/{self.revision}/{self.filename}"


CLIP_ASSETS = tuple(Asset(f"clip-cache/{CLIP_SNAPSHOT}/{name}", CLIP_MODEL, CLIP_REVISION,
                          name, digest, size, size)
                    for name, (size, digest) in CLIP_FILES.items())
NLI_ASSETS = tuple(Asset(f"nli_deberta_xsmall/{name}", NLI_MODEL, NLI_REVISION,
                         name, digest, bound, bound if name == NLI_MODEL_FILE else None)
                   for name, (digest, bound) in NLI_FILES.items())
ASSETS = CLIP_ASSETS + NLI_ASSETS


def checked_path(root, relative):
    """Only operate on trusted local regular files; never follow symlinks."""
    root = Path(root).absolute()
    if root.is_symlink():
        raise ValueError("model root must not be a symlink")
    path = root
    for part in Path(relative).parts:
        if part in {"..", ".", "/", "\\"} or Path(part).is_absolute():
            raise ValueError("invalid model asset path")
        path = path / part
        if path.is_symlink():
            raise ValueError("model asset path must not contain symlinks")
    if not path.is_relative_to(root):
        raise ValueError("model asset escapes root")
    return path


def check_stream(incoming, asset, output=None):
    digest, count = hashlib.sha256(), 0
    while chunk := incoming.read(1024 * 1024):
        count += len(chunk)
        if count > asset.maximum_bytes:
            raise ValueError("model size exceeds pinned bound")
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
    if (not count or (asset.exact_bytes is not None and count != asset.exact_bytes)
            or digest.hexdigest() != asset.sha256):
        raise ValueError("model artifact size or SHA-256 mismatch")


def verify_file(path, asset):
    if not path.is_file() or path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("missing or nonregular model artifact")
    if path.stat().st_size > asset.maximum_bytes:
        raise ValueError("model size exceeds pinned bound")
    with path.open("rb") as incoming:
        check_stream(incoming, asset)


def allowed_download_url(url):
    parts = urlsplit(url)
    host = parts.hostname or ""
    return (parts.scheme == "https" and parts.username is None and parts.password is None
            and parts.port in {None, 443}
            and (host == "huggingface.co" or host.endswith(".hf.co")))


class OfficialRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed_download_url(newurl):
            raise ValueError("unapproved model download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_file(root, asset, opener=None):
    """Verify before publishing; preserve a wrong existing file for operator review."""
    path = checked_path(root, asset.path)
    if path.exists():
        verify_file(path, asset)
        return "already verified"
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = opener or build_opener(OfficialRedirects())
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".model-", suffix=".part",
                                         delete=False) as output:
            temp = Path(output.name)
            with opener.open(Request(asset.url, headers={"User-Agent": "ContextDetective-model-setup/1"}),
                             timeout=60) as incoming:
                if not allowed_download_url(incoming.geturl()):
                    raise ValueError("unapproved model download destination")
                check_stream(incoming, asset, output)
            output.flush()
            os.fsync(output.fileno())
        if path.exists():
            verify_file(path, asset)
            return "already verified"
        # Create without replacing an existing file, even if another installer races.
        os.link(temp, path)
        return "downloaded and verified"
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def verify_exact_tree(root, assets, prefix):
    directory = checked_path(root, prefix)
    if not directory.is_dir():
        raise ValueError("local model directory missing; run explicit model setup")
    expected = {checked_path(root, asset.path): asset for asset in assets}
    actual = set()
    for path in directory.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("unexpected local model filesystem entry")
        if path.is_file():
            actual.add(path)
    if set(expected) != actual:
        raise ValueError("unexpected or missing local model artifacts; use a dedicated model directory")
    for path, asset in expected.items():
        verify_file(path, asset)
    return directory


def verified_clip_snapshot(cache):
    cache = Path(cache).absolute()
    assets = tuple(Asset(asset.path.removeprefix("clip-cache/"), asset.model, asset.revision,
                         asset.filename, asset.sha256, asset.maximum_bytes, asset.exact_bytes)
                   for asset in CLIP_ASSETS)
    return verify_exact_tree(cache, assets, CLIP_SNAPSHOT)


def verify_models(root):
    root = Path(root).absolute()
    verified_clip_snapshot(root / "clip-cache")
    verify_exact_tree(root, NLI_ASSETS, "nli_deberta_xsmall")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.download:
            for asset in ASSETS:
                try:
                    result = download_file(args.root, asset)
                except (OSError, ValueError) as exc:
                    # No signed CDN URLs, private filesystem paths, or provider credentials in logs.
                    raise ValueError(f"setup failed for {asset.path}; check network/disk or preserve and move any mismatched file") from exc
                print(f"{asset.path}: {result}", flush=True)
        verify_models(args.root)
    except (OSError, ValueError) as exc:
        print(f"Model verification failed: {exc if isinstance(exc, ValueError) else 'missing or unreadable local files'}", file=sys.stderr)
        return 1
    print("Pinned CLIP and NLI artifacts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
