"""Extract bounded, untrusted text from already fetched source bytes."""
import hashlib
from dataclasses import dataclass
from html.parser import HTMLParser

from .safe_fetch import FetchedSource, MAX_SOURCE_BYTES

MAX_TEXT_CHARS = 200_000
EXTRACTION_VERSION = "html-text-v1"


class ExtractionRejected(ValueError):
    """The source cannot be safely decoded or has no usable text."""


@dataclass(frozen=True)
class ExtractedSource:
    source_url: str
    content_type: str
    original_sha256: str
    text: str
    extraction_version: str = EXTRACTION_VERSION


class _TextParser(HTMLParser):
    ignored = {"script", "style", "noscript", "template", "svg", "iframe", "head"}
    blocks = {"p", "div", "article", "section", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.ignored_stack = []

    def handle_starttag(self, tag, attrs):
        if self.ignored_stack or tag in self.ignored:
            if tag in self.ignored:
                self.ignored_stack.append(tag)
        elif tag in self.blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.ignored_stack:
            if tag == self.ignored_stack[-1]:
                self.ignored_stack.pop()
        elif tag in self.blocks:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.ignored_stack:
            self.parts.append(data)


def extract_source(source: FetchedSource) -> ExtractedSource:
    """Decode UTF-8 only; retain source hash and never execute source content."""
    if len(source.body) > MAX_SOURCE_BYTES:
        raise ExtractionRejected("source exceeds byte limit")
    try:
        decoded = source.body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionRejected("source is not UTF-8") from exc
    if source.content_type == "text/plain":
        text = decoded
    elif source.content_type == "text/html":
        parser = _TextParser()
        parser.feed(decoded)
        parser.close()
        text = "".join(parser.parts)
    else:
        raise ExtractionRejected("unsupported source content type")
    text = "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
    if not text:
        raise ExtractionRejected("source contains no extractable text")
    if len(text) > MAX_TEXT_CHARS:
        raise ExtractionRejected("extracted text exceeds character limit")
    return ExtractedSource(source.url, source.content_type, hashlib.sha256(source.body).hexdigest(), text)
