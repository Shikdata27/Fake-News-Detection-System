"""Check new articles from RSS/Atom feeds and keep the results for `GET /v1/latest`.

    python -m fakenews.ingest.news              # feeds from feeds.txt
    ... --per-feed 5

Run it again to pick up new articles; addresses already stored are skipped. Check each site's
terms before adding its feed.
"""
from __future__ import annotations

import argparse
import html
import logging
import re
import sqlite3
import time
import uuid
import xml.etree.ElementTree as ET
from contextlib import closing
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

from fakenews.config import ROOT
from fakenews.service import schemas as s
from fakenews.service.contract import to_response
from fakenews.service.fetch import FetchError, download, fetch_article

FEEDS_FILE = ROOT / "feeds.txt"
DB = ROOT / "data" / "cache" / "news.db"
KEEP = 500
FEED_TYPES = ("application/rss+xml", "application/atom+xml", "application/xml", "text/xml",
              "text/html", "text/plain")
ATOM = "{http://www.w3.org/2005/Atom}"
log = logging.getLogger(__name__)


def parse_feed(xml: str) -> list[dict]:
    """Entries with a web link. Feeds are untrusted: entity declarations are refused."""
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError("the feed declares a DTD")
    root = ET.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", xml.lstrip("\ufeff")).strip())
    entries = []
    for node in [*root.iter("item"), *root.iter(f"{ATOM}entry")]:
        link = (node.findtext("link") or "").strip()
        if not link:
            links = [e for e in node.findall(f"{ATOM}link") if e.get("rel", "alternate") == "alternate"]
            link = links[0].get("href", "").strip() if links else ""
        if not link.startswith(("http://", "https://")) or len(link) > s.MAX_URL:
            continue
        title = node.findtext("title") or node.findtext(f"{ATOM}title") or ""
        when = node.findtext("pubDate") or node.findtext(f"{ATOM}published") or node.findtext(f"{ATOM}updated")
        entries.append({"url": link, "title": html.unescape(title).strip(), "published_on": _day(when)})
    return entries


def _day(value: str | None) -> str | None:
    if not value:
        return None
    for parse in (parsedate_to_datetime, datetime.fromisoformat):
        try:
            return parse(value.strip()).date().isoformat()
        except (ValueError, TypeError):
            continue
    return None


def read_feeds(path: Path = FEEDS_FILE) -> list[tuple[str, str]]:
    """Lines of `Name | URL`; `#` starts a comment line."""
    feeds = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, url = (part.strip() for part in line.split("|", 1))
            feeds.append((name, url))
    return feeds


def connect(path: Path = DB) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS items (url TEXT PRIMARY KEY, source TEXT, title TEXT, "
               "published_on TEXT, checked_at TEXT, result TEXT)")
    return db


def latest(limit: int, path: Path = DB) -> list[s.LatestItem]:
    """Newest first. A row written by an older contract is skipped, not served."""
    if not path.exists():
        return []
    with closing(connect(path)) as db:
        rows = db.execute("SELECT url, source, title, published_on, checked_at, result FROM items "
                          "ORDER BY checked_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
    items = []
    for url, source, title, published_on, checked_at, result in rows:
        try:
            items.append(s.LatestItem(url=url, source=source, title=title, published_on=published_on,
                                      checked_at=checked_at,
                                      result=s.VerifyResponse.model_validate_json(result)))
        except ValueError:
            log.warning("Skipping a stored result that no longer fits the contract: %s", url)
    return items


def collect(feeds, verifier, meta, *, per_feed: int = 10, path: Path = DB, pause: float = 1.0) -> dict:
    """`meta(verifier, started)` builds the response metadata."""
    tally = {"checked": 0, "known": 0, "failed": 0}
    with closing(connect(path)) as db:
        for name, feed_url in feeds:
            try:
                entries = parse_feed(download(feed_url, FEED_TYPES)[1])
            except (FetchError, ValueError, ET.ParseError) as e:
                log.warning("Feed %s skipped: %s", name, e)
                tally["failed"] += 1
                continue
            for entry in entries[:per_feed]:
                if db.execute("SELECT 1 FROM items WHERE url = ?", (entry["url"],)).fetchone():
                    tally["known"] += 1
                    continue
                time.sleep(pause)   # one request at a time, unhurried
                try:
                    article = fetch_article(entry["url"])
                except FetchError as e:
                    log.warning("%s: %s", entry["url"], e)
                    tally["failed"] += 1
                    continue
                started = time.time()
                title = article.title or entry["title"]
                result = verifier.verify(article.text[:s.MAX_TEXT], url=article.url, title=title)
                response = to_response(
                    result, request_id=uuid.uuid4().hex, input_type=s.InputType.url, url=article.url,
                    title=title, truncated=len(article.text) > s.MAX_TEXT, meta=meta(verifier, started))
                with db:
                    db.execute("INSERT OR REPLACE INTO items VALUES (?, ?, ?, ?, ?, ?)",
                               (entry["url"], name, title, entry["published_on"],
                                datetime.now(UTC).isoformat(timespec="seconds"),
                                response.model_dump_json()))
                tally["checked"] += 1
        with db:
            db.execute("DELETE FROM items WHERE url NOT IN "
                       "(SELECT url FROM items ORDER BY checked_at DESC, rowid DESC LIMIT ?)", (KEEP,))
    return tally


def main() -> None:
    from fakenews.service.api import build_meta
    from fakenews.service.pipeline import Verifier

    ap = argparse.ArgumentParser(description="Check new articles from the configured feeds")
    ap.add_argument("--per-feed", type=int, default=10)
    ap.add_argument("--feeds", type=Path, default=FEEDS_FILE)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    verifier = Verifier()
    verifier.warmup()
    print(collect(read_feeds(args.feeds), verifier, build_meta, per_feed=args.per_feed))


if __name__ == "__main__":
    main()
