"""Source reputation by *registered host*, never by substring (the old check let
`bbc.com.evil.site` or `notbbc.com` inherit BBC's score)."""
from __future__ import annotations

import ipaddress
import json
from dataclasses import dataclass
from urllib.parse import urlparse

from fakenews.config import MODELS

# Curated, deliberately conservative: reputation of the *publisher*, not of any single article.
# 90+ = established wire/public broadcasters/newspapers of record with corrections policies.
TRUSTED: dict[str, int] = {
    # global
    "reuters.com": 95, "apnews.com": 95, "bbc.com": 93, "bbc.co.uk": 93, "nytimes.com": 90,
    "theguardian.com": 90, "washingtonpost.com": 88, "bloomberg.com": 90, "aljazeera.com": 85,
    "dw.com": 90, "france24.com": 88, "npr.org": 90, "cnn.com": 82,
    # India: wire / public / newspapers of record
    "pti.in": 92, "ptinews.com": 92, "thehindu.com": 90, "indianexpress.com": 88,
    "hindustantimes.com": 84, "timesofindia.indiatimes.com": 80, "ndtv.com": 82,
    "indiatoday.in": 80, "theprint.in": 84, "scroll.in": 82, "livemint.com": 86,
    "business-standard.com": 86, "prasarbharati.gov.in": 80, "pib.gov.in": 85,
    "aajtak.in": 72, "amarujala.com": 72, "jagran.com": 70, "bhaskar.com": 70,
    # fact-checkers (reputation as fact-checkers, signal of *debunking* content)
    "boomlive.in": 90, "altnews.in": 90, "factly.in": 90, "newschecker.in": 88,
    "vishvasnews.com": 88, "factcheck.org": 92, "politifact.com": 92, "snopes.com": 90,
}
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
FACT_CHECKERS = {"boomlive.in", "altnews.in", "factly.in", "newschecker.in", "vishvasnews.com",
                 "factcheck.org", "politifact.com", "snopes.com", "factcrescendo.com",
                 "youturn.in", "logicallyfacts.com", "thequint.com"}
FLAGS_FILE = MODELS / "source_flags.json"  # {domain: label} learned from OpenSources


@dataclass
class SourceInfo:
    host: str | None
    score: int | None      # 0-100, None = unknown
    label: str             # trusted | flagged | unknown | fact_checker | invalid
    note: str


def host_of(url: str) -> str | None:
    try:
        h = urlparse(url if "//" in url else "//" + url).hostname
    except ValueError:
        return None
    if not h:
        return None
    h = h.lower().rstrip(".")
    return h[4:] if h.startswith("www.") else h


def _matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def is_public_ip(value: str) -> bool:
    """True only for globally routable unicast addresses (raises ValueError if not an IP)."""
    ip = ipaddress.ip_address(value.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        # IPv6 forms that carry an IPv4 address must be judged by that address
        embedded = [ip.ipv4_mapped, ip.sixtofour, *(ip.teredo or ())]
        if ip in _NAT64:
            embedded.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if ip.ipv4_mapped:
            return is_public_ip(str(ip.ipv4_mapped))
        if any(e is not None and not is_public_ip(str(e)) for e in embedded):
            return False
    return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_unspecified)


def is_public_host(host: str) -> bool:
    """Cheap first check on the name itself. fetch.py also checks every resolved address."""
    host = host.lower().rstrip(".")
    if host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return False
    try:
        return is_public_ip(host)
    except ValueError:
        return "." in host


def _flags() -> dict[str, str]:
    try:
        return json.loads(FLAGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def score_source(url: str | None) -> SourceInfo:
    host = host_of(url) if url else None
    if not host:
        return SourceInfo(None, None, "invalid", "No usable URL")
    for d in FACT_CHECKERS:
        if _matches(host, d):
            return SourceInfo(host, TRUSTED.get(d, 85), "fact_checker",
                              "A fact-checking organisation: content is typically a debunk")
    for d, s in TRUSTED.items():
        if _matches(host, d):
            return SourceInfo(host, s, "trusted", "Established publisher with editorial standards")
    flags = _flags()
    for d, lab in flags.items():
        if _matches(host, d):
            return SourceInfo(host, 15, "flagged",
                              f"Listed in OpenSources as '{lab}' (dataset label, may be outdated)")
    return SourceInfo(host, None, "unknown",
                      "Not in our reputation lists - this says nothing about its reliability")
