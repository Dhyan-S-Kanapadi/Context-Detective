"""Model installer regressions: all network bytes injected; no live calls."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import pytest

from app.pinned_models import (
    ASSETS, Asset, allowed_download_url, checked_path, download_file,
    verify_exact_tree, verify_file,
)


class Response(BytesIO):
    def __init__(self, data, url="https://cas-bridge.xethub.hf.co/public"):
        super().__init__(data)
        self.url = url

    def geturl(self):
        return self.url


class Opener:
    def __init__(self, data, url="https://cas-bridge.xethub.hf.co/public"):
        self.data, self.url, self.calls = data, url, 0

    def open(self, request, timeout):
        self.calls += 1
        assert request.full_url.startswith("https://huggingface.co/")
        assert timeout == 60
        return Response(self.data, self.url)


def asset(data=b"pinned bytes"):
    return Asset("model/sub/file.bin", "example/test", "f"*40, "file.bin",
                 sha256(data).hexdigest(), len(data), len(data))


def test_canonical_pins_are_distinct_and_bounded():
    assert len(ASSETS) == 12
    assert len({a.path for a in ASSETS}) == len(ASSETS)
    assert all(len(a.sha256) == 64 and len(a.revision) == 40 and a.maximum_bytes > 0
               for a in ASSETS)


def test_install_and_idempotent_offline_reuse(tmp_path):
    entry = asset()
    opener = Opener(b"pinned bytes")
    assert download_file(tmp_path, entry, opener) == "downloaded and verified"
    assert opener.calls == 1
    assert download_file(tmp_path, entry, opener) == "already verified"
    assert opener.calls == 1
    path = tmp_path / entry.path
    verify_file(path, entry)
    assert verify_exact_tree(tmp_path, (entry,), "model") == tmp_path / "model"


@pytest.mark.parametrize("data,url", [
    (b"wrong bytes!", "https://huggingface.co/a"),
    (b"pinned bytes plus excess", "https://huggingface.co/a"),
    (b"short", "https://huggingface.co/a"),
    (b"pinned bytes", "https://unapproved.example/asset"),
])
def test_bad_download_never_publishes_or_keeps_partial(tmp_path, data, url):
    entry = asset()
    with pytest.raises(ValueError):
        download_file(tmp_path, entry, Opener(data, url))
    assert not (tmp_path / entry.path).exists()
    assert not list(tmp_path.rglob("*.part"))


def test_mismatched_existing_bytes_not_overwritten(tmp_path):
    entry = asset()
    path = tmp_path / entry.path
    path.parent.mkdir(parents=True)
    path.write_bytes(b"preserve this")
    opener = Opener(b"pinned bytes")
    with pytest.raises(ValueError):
        download_file(tmp_path, entry, opener)
    assert path.read_bytes() == b"preserve this"
    assert opener.calls == 0


def test_unpinned_alternate_weights_fail_closed(tmp_path):
    entry = asset()
    download_file(tmp_path, entry, Opener(b"pinned bytes"))
    (tmp_path / "model" / "model.safetensors").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="unexpected or missing"):
        verify_exact_tree(tmp_path, (entry,), "model")


def test_symlink_rejected_and_target_preserved(tmp_path):
    outside = tmp_path / "target"
    outside.mkdir()
    (outside / "file.bin").write_bytes(b"pinned bytes")
    (tmp_path / "model").mkdir()
    try:
        (tmp_path / "model" / "sub").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("platform does not allow local symlinks")
    entry = asset()
    with pytest.raises(ValueError, match="symlink"):
        download_file(tmp_path, entry, Opener(b"pinned bytes"))
    assert (outside / "file.bin").read_bytes() == b"pinned bytes"
    with pytest.raises(ValueError):
        checked_path(tmp_path, "../outside")


@pytest.mark.parametrize("url", [
    "http://huggingface.co/x", "https://hf.co.evil.invalid/x",
    "https://user@huggingface.co/x", "https://huggingface.co:8443/x",
])
def test_download_redirect_allowlist(url):
    assert not allowed_download_url(url)
