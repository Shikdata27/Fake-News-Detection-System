"""Safe article fetching for the URL-input path (SSRF-guarded, size/time capped)."""
from __future__ import annotations

import socket
from dataclasses import dataclass

import requests

from fakenews.service.source import host_of, is_public_host
from fakenews.text import normalize

MAX_BYTES = 3_000_000
TIMEOUT = (4, 10)
UA = "Mozilla/5.0 (compatible; FakeNewsVerifier/0.2; +research)"


class FetchError(Exception):
    pass


@dataclass
class Article:
    url: str
    title: str
    text: str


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
    host = host_of(url)
    if not host or not is_public_host(host):
        raise FetchError("URL host is not a public website")
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url
    try:
        # resolve first and re-check every address: blocks DNS names that point at private IPs
        for info in socket.getaddrinfo(host, None):
            if not is_public_host(info[4][0]):
                raise FetchError("URL resolves to a private address")
        r = requests.get(url, headers={"User-Agent": UA}, timeout=TIMEOUT, stream=True,
                         allow_redirects=True)
        for hop in [*r.history, r]:
            if not is_public_host(host_of(hop.url) or ""):
                raise FetchError("redirected to a private address")
        body = b""
        for chunk in r.iter_content(65536):
            body += chunk
            if len(body) > MAX_BYTES:
                break
        r.raise_for_status()
    except FetchError:
        raise
    except (requests.RequestException, OSError) as e:
        raise FetchError(f"Could not download the page ({type(e).__name__})") from e
    html = body.decode(r.encoding or "utf-8", "ignore")
    title, text = _extract(html)
    text = normalize(text)
    if len(text) < 80:
        raise FetchError("Could not extract article text (paywall or script-rendered page?)")
    return Article(url=r.url, title=normalize(title), text=text)
