import hashlib

import pytest

from app.safe_fetch import FetchedSource
from app.source_extraction import ExtractionRejected, MAX_TEXT_CHARS, extract_source


def test_html_text_excludes_scripts_and_retains_provenance():
    body = b'<html><head><title>ignored</title></head><article><h1>Report</h1><p>Rain &amp; wind.</p><script>malicious()</script><style>hidden</style></article></html>'
    result = extract_source(FetchedSource("https://example.test/report", "text/html", body))
    assert result.text == "Report\nRain & wind."
    assert result.original_sha256 == hashlib.sha256(body).hexdigest()
    assert result.source_url == "https://example.test/report"


def test_utf8_plain_text_and_bom():
    result = extract_source(FetchedSource("https://example.test", "text/plain", b'\xef\xbb\xbfhello  world\nsecond line'))
    assert result.text == "hello world\nsecond line"


@pytest.mark.parametrize("kind,body", [("text/plain", b'\xff'), ("text/html", b'<script>only code</script>'), ("image/png", b'abc'), ("text/plain", b'x' * (MAX_TEXT_CHARS + 1))], ids=["invalid-utf8", "script-only", "unsupported", "oversized"])
def test_rejects_invalid_empty_unsupported_and_oversized_text(kind, body):
    with pytest.raises(ExtractionRejected):
        extract_source(FetchedSource("https://example.test", kind, body))
