"""SSRF, redirect and error handling of the URL fetcher. No internet access needed."""
import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fakenews.service import fetch
from fakenews.service.fetch import FetchError, download, fetch_article
from fakenews.service.source import is_public_ip

PUBLIC = "93.184.216.34"
ARTICLE = ("<html><head><title>Story</title></head><body><article><p>"
           + "The city council approved the annual budget after a long debate on Tuesday. " * 6
           + "</p></article></body></html>")


@pytest.mark.parametrize("ip,ok", [
    ("8.8.8.8", True), ("2606:4700:4700::1111", True),
    ("127.0.0.1", False), ("10.0.0.1", False), ("172.16.5.4", False), ("192.168.1.1", False),
    ("169.254.169.254", False), ("100.64.0.1", False), ("0.0.0.0", False), ("224.0.0.1", False),
    ("255.255.255.255", False), ("192.0.2.1", False), ("198.18.0.1", False),
    ("::1", False), ("fc00::1", False), ("fe80::1%eth0", False), ("::ffff:127.0.0.1", False),
    ("::ffff:10.0.0.1", False), ("2002:7f00:0001::1", False), ("64:ff9b::a9fe:a9fe", False),
])
def test_only_globally_routable_addresses_pass(ip, ok):
    assert is_public_ip(ip) is ok


@pytest.mark.parametrize("url", [
    "", "   ", "http://", "https:///path", "ftp://example.com/x", "file:///etc/passwd",
    "gopher://example.com", "javascript:alert(1)", "http://user:pw@example.com/",
    "http://example.com:22/", "http://example.com:8000/", "http://example.com:99999/",
    "http://[not-an-ip/", "http://exa mple.com/", "http://intranet/", "http://localhost./x",
    "http://127.0.0.1/", "http://[::1]/", "http://169.254.169.254/latest/meta-data",
])
def test_invalid_or_internal_urls_are_refused_without_any_connection(url, monkeypatch):
    monkeypatch.setattr(fetch, "_open", lambda *a: pytest.fail("must not connect"))
    monkeypatch.setattr(fetch.socket, "getaddrinfo", lambda *a, **k: pytest.fail("no lookup"))
    with pytest.raises(FetchError):
        fetch_article(url)


def dns(table):
    def lookup(host, port, *a, **k):
        if host not in table:
            raise OSError("no such host")
        return [(2, 1, 6, "", (ip, port)) for ip in table[host]]
    return lookup


class Reply:
    def __init__(self, status=200, headers=None, body=b""):
        self.status = status
        self.headers = {"Content-Type": "text/html; charset=utf-8", **(headers or {})}
        self.body = body

    def read1(self, amt, decode_content=True):
        chunk, self.body = self.body[:amt], self.body[amt:]
        return chunk

    def close(self):
        pass


def serve(monkeypatch, table, replies):
    """replies: {url: Reply}. Returns the list of (url, ip) actually connected to."""
    seen = []

    def opener(target, ip, timeout):
        seen.append((target.url, ip))
        return replies[target.url]

    monkeypatch.setattr(fetch.socket, "getaddrinfo", dns(table))
    monkeypatch.setattr(fetch, "_open", opener)
    return seen


@pytest.mark.parametrize("address", ["10.0.0.5", "127.0.0.1", "169.254.169.254", "::1"])
def test_public_name_resolving_to_private_address_is_refused(monkeypatch, address):
    seen = serve(monkeypatch, {"sneaky.example": [address]}, {})
    with pytest.raises(FetchError, match="private or reserved"):
        download("https://sneaky.example/")
    assert seen == []


def test_one_private_answer_among_public_ones_is_enough_to_refuse(monkeypatch):
    seen = serve(monkeypatch, {"mixed.example": [PUBLIC, "10.0.0.1"]}, {})
    with pytest.raises(FetchError):
        download("https://mixed.example/")
    assert seen == []


@pytest.mark.parametrize("location", [
    "http://127.0.0.1/admin", "http://169.254.169.254/latest", "http://inside.example/",
    "file:///etc/passwd", "http://public.example:22/",
])
def test_unsafe_redirect_is_never_requested(monkeypatch, location):
    start = "https://public.example/go"
    seen = serve(monkeypatch, {"public.example": [PUBLIC], "inside.example": ["192.168.0.10"]},
                 {start: Reply(302, {"Location": location})})
    with pytest.raises(FetchError):
        download(start)
    assert seen == [(start, PUBLIC)]


def test_relative_redirect_is_followed_and_each_hop_is_pinned(monkeypatch):
    seen = serve(monkeypatch, {"public.example": [PUBLIC]}, {
        "https://public.example/a": Reply(301, {"Location": "/b"}),
        "https://public.example/b": Reply(body=ARTICLE.encode())})
    art = fetch_article("public.example/a")
    assert art.url == "https://public.example/b" and "city council" in art.text
    assert [ip for _, ip in seen] == [PUBLIC, PUBLIC]


@pytest.mark.parametrize("reply,message", [
    (Reply(404), "HTTP 404"), (Reply(500), "HTTP 500"), (Reply(403), "HTTP 403"),
    (Reply(302), "without a destination"),
    (Reply(headers={"Content-Type": "application/pdf"}), "not a web page"),
    (Reply(302, {"Location": "https://public.example/x"}), "Too many redirects"),
])
def test_http_errors(monkeypatch, reply, message):
    serve(monkeypatch, {"public.example": [PUBLIC]}, {"https://public.example/x": reply})
    with pytest.raises(FetchError, match=message):
        download("https://public.example/x")


def test_unknown_host_and_network_errors_become_fetch_errors(monkeypatch):
    serve(monkeypatch, {"public.example": [PUBLIC]}, {})
    with pytest.raises(FetchError, match="resolve"):
        download("https://nowhere.example/")

    def boom(*a):
        raise TimeoutError
    monkeypatch.setattr(fetch, "_open", boom)
    with pytest.raises(FetchError, match="Could not download"):
        download("https://public.example/")


def test_body_is_capped_and_hindi_is_decoded_without_a_declared_charset(monkeypatch):
    monkeypatch.setattr(fetch, "MAX_BYTES", 1000)
    body = "<p>" + "हिंदी समाचार " * 500
    serve(monkeypatch, {"public.example": [PUBLIC]}, {
        "https://public.example/": Reply(headers={"Content-Type": "text/html"},
                                         body=body.encode())})
    _, html = download("https://public.example/")
    assert html.startswith("<p>हिंदी") and len(html.encode()) <= 1003


def test_https_connects_to_checked_ip_but_verifies_the_host_name(monkeypatch):
    made = {}

    class Pool:
        def __init__(self, host, port, **kw):
            made.update(host=host, port=port, **kw)

        def urlopen(self, method, path, **kw):
            made.update(path=path, **kw)
            return Reply(body=b"ok")

    monkeypatch.setattr(fetch.urllib3, "HTTPSConnectionPool", Pool)
    monkeypatch.setattr(fetch.socket, "getaddrinfo", dns({"www.public.example": [PUBLIC]}))
    download("https://www.public.example/a?q=1")
    assert made["host"] == PUBLIC and made["path"] == "/a?q=1"
    assert made["server_hostname"] == made["assert_hostname"] == "www.public.example"
    assert made["headers"]["Host"] == "www.public.example"
    assert made["cert_reqs"] == "CERT_REQUIRED" and made["redirect"] is False


# ------------------------------------------------------------------ real sockets, local server
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/gzip":
            self._send(200, gzip.compress(ARTICLE.encode()), {"Content-Encoding": "gzip"})
        elif self.path == "/redirect":
            self._send(302, b"", {"Location": "/gzip"})
        elif self.path == "/to-private":
            self._send(302, b"", {"Location": "http://10.255.255.1/"})
        else:
            self._send(404, b"missing")

    def _send(self, status, body, headers=None):
        self.send_response(status)
        for k, v in {"Content-Type": "text/html", "Content-Length": str(len(body)),
                     **(headers or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def local_site(monkeypatch):
    """A real HTTP server. Only its own loopback address is allowed, only inside this test."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    monkeypatch.setattr(fetch, "PORTS", {"http": port})
    monkeypatch.setattr(fetch, "is_public_host", lambda h: h == "127.0.0.1")
    monkeypatch.setattr(fetch, "is_public_ip", lambda ip: ip == "127.0.0.1")
    yield f"http://127.0.0.1:{port}"
    server.shutdown()
    server.server_close()


def test_real_redirect_and_gzip(local_site):
    art = fetch_article(f"{local_site}/redirect")
    assert art.url.endswith("/gzip") and "city council" in art.text


def test_real_redirect_to_private_address_and_404(local_site):
    with pytest.raises(FetchError, match="not a public website"):
        download(f"{local_site}/to-private")
    with pytest.raises(FetchError, match="HTTP 404"):
        download(f"{local_site}/nothing")
