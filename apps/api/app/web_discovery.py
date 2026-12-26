"""Opt-in Tavily discovery; returned snippets are untrusted leads, not evidence."""
import json
from dataclasses import dataclass
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_RESPONSE_BYTES = 1_000_000


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class DiscoveryLead:
    url: str
    title: str
    snippet: str
    provider: str = "tavily"


class DiscoveryUnavailable(RuntimeError):
    """Provider failure without exposing credentials or provider response bodies."""


def valid_lead_url(url: str) -> bool:
    """Filter malformed provider output; safe fetch still validates DNS and HTTPS."""
    if not isinstance(url, str) or len(url) > 4096 or any(ord(char) < 32 or ord(char) == 127 for char in url):
        return False
    try:
        parsed = urlsplit(url)
        return bool(parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username and not parsed.password and parsed.port in (None, 80, 443))
    except ValueError:
        return False


class TavilySearch:
    def __init__(self, api_key: str, *, timeout: float = 10.0, opener=None):
        if not api_key or not 0 < timeout <= 30:
            raise ValueError("a provider key and timeout of at most 30 seconds are required")
        self._api_key, self._timeout, self._opener = api_key, timeout, opener or build_opener(_NoRedirect()).open

    def search(self, query: str, *, limit: int = 5) -> list[DiscoveryLead]:
        if not isinstance(query, str) or not query.strip() or len(query) > 2000 or not 1 <= limit <= 10:
            raise ValueError("query must contain 1–2000 characters and limit must be 1–10")
        payload = json.dumps({"query": query, "max_results": limit, "search_depth": "basic", "include_raw_content": False}).encode()
        request = Request("https://api.tavily.com/search", data=payload, headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}, method="POST")
        try:
            with self._opener(request, timeout=self._timeout) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise ValueError("response too large")
            data = json.loads(body)
            if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                raise ValueError("invalid response")
        except Exception:
            raise DiscoveryUnavailable("text discovery provider unavailable") from None
        leads, seen = [], set()
        for item in data["results"]:
            if not isinstance(item, dict):
                continue
            url, title, snippet = item.get("url"), item.get("title"), item.get("content", "")
            if not all(isinstance(value, str) for value in (url, title, snippet)):
                continue
            if not valid_lead_url(url) or url in seen:
                continue
            seen.add(url)
            leads.append(DiscoveryLead(url=url, title=title[:500], snippet=snippet[:4000]))
            if len(leads) >= limit:
                break
        return leads
