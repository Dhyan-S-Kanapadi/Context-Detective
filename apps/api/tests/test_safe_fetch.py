import socket

import pytest

from app.safe_fetch import FetchRejected, MAX_SOURCE_BYTES, fetch_source


def resolver(addresses):
    return lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443)) for address in addresses]


class Response:
    status = 200
    def __init__(self, body=b"hello", content_type="text/plain", encoding="identity"):
        self.body, self.content_type, self.encoding = body, content_type, encoding
    def getheader(self, name, default=""):
        return {"Content-Type": self.content_type, "Content-Encoding": self.encoding}.get(name, default)
    def read1(self, limit):
        chunk, self.body = self.body[:limit], self.body[limit:]
        return chunk


class Connection:
    def __init__(self, response): self.response, self.closed, self.requested = response, False, None
    def request(self, *args, **kwargs): self.requested = (args, kwargs)
    def getresponse(self): return self.response
    def close(self): self.closed = True


def test_fetch_pins_public_dns_and_bounds_response():
    connection = Connection(Response())
    target = []
    result = fetch_source("https://example.test/a?q=1", resolver=resolver(["93.184.216.34"]), connection_factory=lambda host, ip, timeout: (target.append((host, ip, timeout)) or connection))
    assert result.body == b"hello" and result.content_type == "text/plain"
    assert target[0][:2] == ("example.test", "93.184.216.34")
    assert 0 < target[0][2] <= 10.0 and connection.closed
    assert connection.requested[0] == ("GET", "/a?q=1")


@pytest.mark.parametrize("url,addresses", [("http://example.test/", ["93.184.216.34"]), ("https://user@example.test/", ["93.184.216.34"]), ("https://example.test:8443/", ["93.184.216.34"]), ("https://example.test/", ["127.0.0.1"]), ("https://example.test/", ["93.184.216.34", "169.254.169.254"])])
def test_fetch_rejects_unsafe_targets(url, addresses):
    with pytest.raises(FetchRejected): fetch_source(url, resolver=resolver(addresses))


@pytest.mark.parametrize("address", ["::ffff:127.0.0.1", "::ffff:169.254.169.254", "::ffff:10.0.0.1", "ff02::1", "224.0.0.1"])
def test_fetch_rejects_mapped_private_and_multicast_addresses(address):
    with pytest.raises(FetchRejected):
        fetch_source("https://example.test/", resolver=resolver([address]))


@pytest.mark.parametrize("response", [Response(b"x" * (MAX_SOURCE_BYTES + 1)), Response(content_type="image/png"), Response(encoding="gzip")])
def test_fetch_rejects_unsafe_responses(response):
    connection = Connection(response)
    with pytest.raises(FetchRejected): fetch_source("https://example.test/", resolver=resolver(["93.184.216.34"]), connection_factory=lambda *_: connection)
    assert connection.closed


def test_redirect_is_not_followed():
    response = Response(); response.status = 302
    connection = Connection(response)
    with pytest.raises(FetchRejected, match="redirects"):
        fetch_source("https://example.test/", resolver=resolver(["93.184.216.34"]), connection_factory=lambda *_: connection)


def test_slow_body_is_stopped_at_deadline(monkeypatch):
    import app.safe_fetch as safe_fetch
    times = iter([0.0, 0.0, 0.0, 0.0, 0.1, 11.0])
    monkeypatch.setattr(safe_fetch.time, "monotonic", lambda: next(times))
    connection = Connection(Response(b"x" * 100_000))
    with pytest.raises(FetchRejected, match="deadline"):
        fetch_source("https://example.test/", resolver=resolver(["93.184.216.34"]), connection_factory=lambda *_: connection)
    assert connection.closed


def test_dns_time_counts_towards_fetch_budget(monkeypatch):
    import app.safe_fetch as safe_fetch
    times = iter([0.0, 11.0])
    monkeypatch.setattr(safe_fetch.time, "monotonic", lambda: next(times))
    with pytest.raises(FetchRejected, match="deadline"):
        fetch_source("https://example.test/", resolver=resolver(["93.184.216.34"]),
                     connection_factory=lambda *_: pytest.fail("connection must not start"))


def test_request_time_reduces_header_timeout(monkeypatch):
    import app.safe_fetch as safe_fetch
    times = iter([0.0, 2.0, 5.0, 6.0, 6.0])
    monkeypatch.setattr(safe_fetch.time, "monotonic", lambda: next(times))
    class Sock:
        def __init__(self): self.timeouts = []
        def settimeout(self, value): self.timeouts.append(value)
    connection = Connection(Response(b""))
    connection.sock = Sock()
    timeouts = []
    fetch_source("https://example.test/", resolver=resolver(["93.184.216.34"]),
                 connection_factory=lambda host, ip, timeout: (timeouts.append(timeout) or connection))
    assert timeouts == [8.0]
    assert connection.sock.timeouts == [5.0, 4.0]
