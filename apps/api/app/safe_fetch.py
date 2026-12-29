"""Bounded HTTPS fetches with DNS validation and pinned connections."""
import http.client
import ipaddress
import socket
import ssl
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlsplit

MAX_SOURCE_BYTES = 2_000_000


class FetchRejected(ValueError):
    """A source URL or response violates the fetch policy."""


@dataclass(frozen=True)
class FetchedSource:
    url: str
    content_type: str
    body: bytes
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def public_addresses(hostname: str, resolver=socket.getaddrinfo) -> list[str]:
    try:
        records = resolver(hostname, 443, type=socket.SOCK_STREAM)
        addresses = list(dict.fromkeys(record[4][0] for record in records))
        def is_public(address):
            ip = ipaddress.ip_address(address)
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            return ip.is_global and not ip.is_multicast and not ip.is_unspecified
        if not addresses or any(not is_public(address) for address in addresses):
            raise FetchRejected("source hostname must resolve only to public addresses")
        return addresses
    except (OSError, ValueError) as exc:
        raise FetchRejected("source hostname could not be safely resolved") from exc


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, hostname: str, address: str, timeout: float):
        super().__init__(hostname, 443, timeout=timeout, context=ssl.create_default_context())
        self._address = address

    def connect(self):
        raw = socket.create_connection((self._address, 443), self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            raw.close()
            raise


def fetch_source(url: str, *, resolver=socket.getaddrinfo, connection_factory=_PinnedHTTPSConnection, timeout: float = 10.0) -> FetchedSource:
    """Fetch a public HTTPS text source; redirects and compression are rejected.

    DNS is checked once, then the socket is connected to the checked IP while
    TLS verifies the original hostname. This prevents DNS rebinding at connect.
    """
    if not isinstance(url, str) or len(url) > 4096 or not 0 < timeout <= 30:
        raise FetchRejected("invalid URL or timeout")
    deadline = time.monotonic() + timeout

    def remaining_time():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FetchRejected("source fetch deadline exceeded")
        return remaining

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        if parsed.scheme != "https" or not hostname or parsed.username or parsed.password or parsed.port not in (None, 443):
            raise FetchRejected("only public HTTPS URLs on port 443 are allowed")
        if any(ord(char) < 32 or ord(char) == 127 for char in url):
            raise FetchRejected("URL contains control characters")
        hostname = hostname.encode("idna").decode("ascii")
        address = public_addresses(hostname, resolver)[0]
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        connection = connection_factory(hostname, address, remaining_time())
        try:
            connection.request("GET", path, headers={"Host": hostname, "Accept": "text/html,text/plain", "Accept-Encoding": "identity", "User-Agent": "ContextDetective/1.0"})
            remaining = remaining_time()
            if getattr(connection, "sock", None) is not None:
                connection.sock.settimeout(remaining)
            response = connection.getresponse()
            remaining_time()
            if response.status != 200:
                raise FetchRejected("source returned a non-200 response; redirects are not followed")
            if response.getheader("Content-Encoding", "identity").lower() not in ("", "identity"):
                raise FetchRejected("compressed responses are not accepted")
            content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type not in {"text/html", "text/plain"}:
                raise FetchRejected("source must return HTML or plain text")
            chunks, size = [], 0
            while True:
                remaining = remaining_time()
                if getattr(connection, "sock", None) is not None:
                    connection.sock.settimeout(remaining)
                chunk = response.read1(min(65536, MAX_SOURCE_BYTES + 1 - size))
                if not chunk:
                    break
                chunks.append(chunk)
                size += len(chunk)
                if size > MAX_SOURCE_BYTES:
                    raise FetchRejected("source response exceeds size limit")
            body = b"".join(chunks)
            return FetchedSource(url=url, content_type=content_type, body=body)
        finally:
            connection.close()
    except FetchRejected:
        raise
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise FetchRejected("source fetch failed") from exc
