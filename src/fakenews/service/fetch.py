"""Safe article fetching for the URL-input path (SSRF-guarded, size/time capped).

Every hop (the first URL and each redirect) goes through the same steps:
  1. only http/https on ports 80/443, no credentials in the URL;
  2. resolve the host once and require *every* address to be globally routable;
  3. connect to that checked IP address itself (Host header, SNI and certificate check still use the
     host name), so a second DNS answer cannot swap in an internal address;
  4. never let the HTTP library follow redirects on its own.
Environment proxies are deliberately ignored: a proxy would do its own DNS resolution.
"""
from __future__ import annotations

import re
import socket
import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import certifi
import urllib3
from requests.utils import requote_uri

from fakenews.service.source import is_public_host, is_public_ip
from fakenews.text import normalize

MAX_BYTES = 3_000_000          # of decompressed body
CONNECT_TIMEOUT, READ_TIMEOUT = 4, 10
TOTAL_TIMEOUT = 20             # whole fetch, including redirects
MAX_REDIRECTS = 5
PORTS = {"http": 80, "https": 443}
CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
UA = "Mozilla/5.0 (compatible; FakeNewsVerifier/0.2; +research)"

_META_CHARSET = re.compile(rb"<meta[^>]+charset=[\"']?\s*([A-Za-z0-9_\-]+)", re.I)


class FetchError(Exception):
    """`code` is stable for API clients; the message is for people."""

    def __init__(self, message: str, code: str = "url_unreachable"):
        super().__init__(message)
        self.code = code


@dataclass
class Article:
    url: str
    title: str
    text: str


@dataclass
class _Target:
    url: str
    scheme: str
    host: str
    port: int
    path: str


def _parse(url: str) -> _Target:
    url = (url or "").strip()
    if not url:
        raise FetchError("No URL given", "url_not_allowed")
    if "://" not in url:
        url = "https://" + url
    try:
        parts = urlsplit(url)
        scheme, host = parts.scheme.lower(), (parts.hostname or "").rstrip(".")
        if scheme not in PORTS:
            raise FetchError("Only http and https links are supported", "url_not_allowed")
        port = parts.port or PORTS[scheme]
        if parts.username is not None or parts.password is not None:
            raise FetchError("Links containing a user name or password are not allowed", "url_not_allowed")
        host = host.encode("idna").decode("ascii").lower() if not host.isascii() else host
    except (ValueError, UnicodeError) as e:
        raise FetchError("That is not a valid URL", "url_not_allowed") from e
    if not host or any(c.isspace() for c in host) or not is_public_host(host):
        raise FetchError("URL host is not a public website", "url_not_allowed")
    if port not in PORTS.values():
        raise FetchError("Only the standard web ports (80 and 443) are allowed", "url_not_allowed")
    path = requote_uri(parts.path or "/") + (f"?{requote_uri(parts.query)}" if parts.query else "")
    return _Target(url, scheme, host, port, path)


def _resolve(host: str, port: int) -> str:
    """Return one address to connect to, only if *all* addresses for the host are public."""
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        addresses = [info[4][0] for info in infos]
        if not addresses or not all(is_public_ip(a) for a in addresses):
            raise FetchError("URL resolves to a private or reserved address", "url_not_allowed")
    except (OSError, ValueError, UnicodeError) as e:
        raise FetchError("Could not resolve that host name") from e
    return addresses[0]


def _open(target: _Target, ip: str, timeout: float, accept: str = "text/html,application/xhtml+xml"):
    """One GET to the pinned `ip`. No redirects, no retries, body not preloaded."""
    limits = urllib3.Timeout(connect=min(CONNECT_TIMEOUT, timeout), read=min(READ_TIMEOUT, timeout))
    if target.scheme == "https":
        pool = urllib3.HTTPSConnectionPool(
            ip, target.port, timeout=limits, retries=False, cert_reqs="CERT_REQUIRED",
            ca_certs=certifi.where(), server_hostname=target.host, assert_hostname=target.host)
    else:
        pool = urllib3.HTTPConnectionPool(ip, target.port, timeout=limits, retries=False)
    host = f"[{target.host}]" if ":" in target.host else target.host
    headers = {"Host": host, "User-Agent": UA, "Accept": accept,
               "Accept-Encoding": "gzip, deflate"}
    return pool.urlopen("GET", target.path, headers=headers, redirect=False, retries=False,
                        preload_content=False, assert_same_host=False)


def _read_capped(response, deadline: float) -> bytes:
    body = bytearray()
    while len(body) < MAX_BYTES:
        if time.monotonic() > deadline:
            raise FetchError("The page took too long to download")
        chunk = response.read1(65536, decode_content=True)
        if not chunk:
            break
        body += chunk
    return bytes(body[:MAX_BYTES])


def _decode(body: bytes, content_type: str) -> str:
    declared = re.search(r"charset=[\"']?([\w\-]+)", content_type, re.I)
    meta = _META_CHARSET.search(body[:4096])
    charset = (declared.group(1) if declared else
               meta.group(1).decode("ascii") if meta else "utf-8")
    try:
        return body.decode(charset, "replace")
    except LookupError:
        return body.decode("utf-8", "replace")


def download(url: str, types: tuple[str, ...] = CONTENT_TYPES) -> tuple[str, str]:
    """Return (final_url, html), following redirects under the rules above."""
    deadline = time.monotonic() + TOTAL_TIMEOUT
    target = _parse(url)
    for _ in range(MAX_REDIRECTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FetchError("The page took too long to download")
        ip = _resolve(target.host, target.port)
        response = None
        try:
            response = (_open(target, ip, remaining) if types is CONTENT_TYPES
                        else _open(target, ip, remaining, ", ".join(types)))
            status = response.status
            if status in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")
                if not location:
                    raise FetchError("The site sent a redirect without a destination")
                target = _parse(urljoin(target.url, location))
                continue
            if status != 200:
                raise FetchError(f"The site returned HTTP {status}")
            content_type = response.headers.get("Content-Type", "")
            if content_type and not content_type.lower().startswith(types):
                raise FetchError("The link is not a web page", "url_not_article")
            return target.url, _decode(_read_capped(response, deadline), content_type)
        except (urllib3.exceptions.HTTPError, OSError, ValueError) as e:
            raise FetchError(f"Could not download the page ({type(e).__name__})") from e
        finally:
            if response is not None:
                response.close()
    raise FetchError("Too many redirects")


def _extract(html: str) -> tuple[str, str]:
    try:
        import trafilatura

        text = trafilatura.extract(html, include_comments=False, favor_recall=True) or ""
        meta = trafilatura.extract_metadata(html)
        return (meta.title if meta and meta.title else ""), text
    except ImportError:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for t in soup(["script", "style", "nav", "footer", "aside"]):
            t.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        return title, " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))


def fetch_article(url: str) -> Article:
    final_url, html = download(url)
    try:
        title, text = _extract(html)
    except Exception as e:   # third-party HTML parsers: any failure means "no article"
        raise FetchError("Could not extract article text (paywall or script-rendered page?)",
                         "url_not_article") from e
    text = normalize(text)
    if len(text) < 80:
        raise FetchError("Could not extract article text (paywall or script-rendered page?)", "url_not_article")
    return Article(url=final_url, title=normalize(title), text=text)
