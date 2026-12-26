"""Explicit SerpApi Lens discovery for an already-public image URL."""
import json
import socket
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener

from .web_discovery import DiscoveryLead, DiscoveryUnavailable, MAX_RESPONSE_BYTES, _NoRedirect
from .safe_fetch import FetchRejected, public_addresses


class SerpApiLens:
    def __init__(self, api_key: str, *, timeout: float = 10.0, opener=None, resolver=socket.getaddrinfo):
        if not api_key or not 0 < timeout <= 30:
            raise ValueError("a provider key and timeout of at most 30 seconds are required")
        self._api_key, self._timeout = api_key, timeout
        self._opener = opener or build_opener(_NoRedirect()).open
        self._resolver = resolver

    def search_public_image(self, image_url: str, *, limit: int = 5) -> list[DiscoveryLead]:
        """Send an already-public image URL to SerpApi; caller authorizes disclosure."""
        if not isinstance(image_url, str) or len(image_url) > 4096 or not 1 <= limit <= 10:
            raise ValueError("invalid image URL or result limit")
        try:
            parsed = urlsplit(image_url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.port not in (None, 443):
                raise ValueError("image URL must be public HTTPS")
            if any(ord(char) < 32 or ord(char) == 127 for char in image_url):
                raise ValueError("image URL must be public HTTPS")
            public_addresses(parsed.hostname, self._resolver)
        except (ValueError, FetchRejected):
            raise ValueError("image URL must be public HTTPS") from None
        request = Request("https://serpapi.com/search?" + urlencode({"engine": "google_lens", "url": image_url, "api_key": self._api_key}), headers={"Accept": "application/json"})
        try:
            with self._opener(request, timeout=self._timeout) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise ValueError("response too large")
            data = json.loads(body)
            if not isinstance(data, dict) or "error" in data or not isinstance(data.get("visual_matches", []), list):
                raise ValueError("invalid provider response")
        except Exception:
            raise DiscoveryUnavailable("image discovery provider unavailable") from None
        leads, seen = [], set()
        for item in data.get("visual_matches", []):
            if not isinstance(item, dict): continue
            url, title = item.get("link"), item.get("title")
            if not isinstance(url, str) or not isinstance(title, str): continue
            try:
                candidate = urlsplit(url)
                if candidate.scheme not in {"http", "https"} or not candidate.hostname or candidate.username or candidate.password or url in seen: continue
            except ValueError:
                continue
            seen.add(url)
            leads.append(DiscoveryLead(url, title[:500], "", "serpapi_lens"))
            if len(leads) >= limit: break
        return leads
