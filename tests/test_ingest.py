"""Live ingestion: no network, no real models."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fakenews.ingest import factchecks, news
from fakenews.retrieval.index import prepare
from fakenews.service.fetch import Article, FetchError


def review(claim="A long enough claim about hot water", rating="False",
           url="https://factly.in/a", day="2026-12-01"):
    return {"claimReviewed": claim, "url": url, "datePublished": day,
            "reviewRating": {"alternateName": rating}}


def write_feed(path, *reviews):
    path.write_text(json.dumps({"dataFeedElement": [{"item": list(reviews)}, {"item": None}]}),
                    encoding="utf-8")
    return path


def test_incomplete_reviews_and_impossible_dates_are_dropped(tmp_path):
    feed = write_feed(tmp_path / "f.json", review(day="2923-01-02"), review(rating=""),
                      review(claim=None), review(url="javascript:alert(1)"))
    rows = factchecks.parse_feed(feed)
    assert len(rows) == 1
    assert rows.iloc[0].reviewDatePublished == ""


class FakeModel:
    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, **_):
        return np.ones((len(texts), 4), dtype="float32")


def test_update_adds_only_new_rows_and_keeps_the_old_files(tmp_path):
    old = factchecks.parse_feed(write_feed(tmp_path / "old.json", review()))
    prepare(old).to_parquet(tmp_path / "meta.parquet")
    np.save(tmp_path / "embeddings.npy", np.zeros((1, 4), dtype="float16"))
    feed = write_feed(tmp_path / "new.json", review(),
                      review(claim="Another claim that was checked today", url="https://factly.in/b"))

    rows = factchecks.new_rows(pd.read_parquet(tmp_path / "meta.parquet"), factchecks.parse_feed(feed))
    assert len(rows) == 1
    assert factchecks.add_to_index(rows, tmp_path, FakeModel()) == 2

    meta, emb = pd.read_parquet(tmp_path / "meta.parquet"), np.load(tmp_path / "embeddings.npy")
    assert len(meta) == len(emb) == 2
    assert meta.iloc[1].url == "https://factly.in/b" and emb[1].tolist() == [1, 1, 1, 1]
    assert len(np.load(tmp_path / "previous" / "embeddings.npy")) == 1


RSS = """<?xml version="1.0" encoding="UTF-8"?><rss><channel>
<item><title>First &amp;amp; foremost</title><link>https://example.org/1</link>
<pubDate>Thu, 17 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>Bad link</title><link>file:///etc/passwd</link></item></channel></rss>"""
ATOM = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Second</title>
<link href="https://example.org/2"/><updated>2026-12-16T09:00:00Z</updated></entry></feed>"""


def test_rss_and_atom():
    assert news.parse_feed(RSS) == [
        {"url": "https://example.org/1", "title": "First & foremost", "published_on": "2026-12-17"}]
    assert news.parse_feed(ATOM)[0]["url"] == "https://example.org/2"


def test_a_feed_with_entities_is_refused():
    with pytest.raises(ValueError):
        news.parse_feed('<!DOCTYPE r [<!ENTITY a "aaaa">]><rss/>')


def test_collect_skips_failures_and_known_articles(tmp_path, monkeypatch):
    from fakenews.service.api import build_meta
    from fakes import FakeScorer
    from fakes import verifier as fake_verifier

    def article(url):
        if url.endswith("2"):
            raise FetchError("paywall")
        return Article(url=url, title="Title", text="An ordinary article about a village fair. " * 5)

    monkeypatch.setattr(news, "download", lambda url, types: (url, RSS if url == "rss" else ATOM))
    monkeypatch.setattr(news, "fetch_article", article)
    db, feeds = tmp_path / "news.db", [("A", "rss"), ("B", "atom")]
    verifier = fake_verifier([], FakeScorer())

    assert news.collect(feeds, verifier, build_meta, path=db, pause=0) == {
        "checked": 1, "known": 0, "failed": 1}
    assert news.collect(feeds, verifier, build_meta, path=db, pause=0)["known"] == 1
    [item] = news.latest(10, db)
    assert item.url == "https://example.org/1" and item.result.verdict == "none"
