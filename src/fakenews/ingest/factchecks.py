"""Add newly published fact-checks to the claim index.

    python -m fakenews.ingest.factchecks --dry-run     # show what would be added
    python -m fakenews.ingest.factchecks               # download, embed, add
    ... --feed FILE                                    # use an already downloaded feed

Source: the public ClaimReview feed of Data Commons (schema.org, about 200 MB, no key).
Restart the API afterwards: it reads the index when it starts. Stop it first on a small machine,
as the update loads the retrieval model too.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from fakenews.config import DATA_PROC
from fakenews.retrieval.index import INDEX_DIR, _model, embed_passages, prepare

FEED_URL = "https://storage.googleapis.com/datacommons-feeds/factcheck/latest/data.json"
CACHE = DATA_PROC.parent / "cache"
MAX_FEED_BYTES = 1_000_000_000
FILES = ("embeddings.npy", "meta.parquet")


def download_feed(url: str = FEED_URL, to: Path = CACHE / "claimreview_feed.json") -> Path:
    to.parent.mkdir(parents=True, exist_ok=True)
    part, size = to.with_suffix(".part"), 0
    with requests.get(url, stream=True, timeout=60) as res:
        res.raise_for_status()
        with open(part, "wb") as f:
            for chunk in res.iter_content(1 << 20):
                size += len(chunk)
                if size > MAX_FEED_BYTES:
                    raise RuntimeError("The feed is far larger than expected; nothing was changed.")
                f.write(chunk)
    os.replace(part, to)
    return to


def _date(value, latest: str) -> str:
    """The feed contains typos such as year 2923: keep only plausible dates."""
    text = str(value or "")[:10]
    try:
        date.fromisoformat(text)
    except ValueError:
        return ""
    return text if "1990-01-01" <= text <= latest else ""


def parse_feed(path: Path) -> pd.DataFrame:
    """The feed -> the raw columns that `prepare` expects. Incomplete reviews are skipped."""
    with open(path, encoding="utf-8") as f:
        elements = json.load(f)["dataFeedElement"]
    latest = (date.today() + timedelta(days=1)).isoformat()
    rows = []
    for element in elements:
        items = element.get("item") or []
        for item in items if isinstance(items, list) else [items]:
            if not isinstance(item, dict):
                continue
            rating = item.get("reviewRating")
            rating = rating.get("alternateName") if isinstance(rating, dict) else None
            claim, url = item.get("claimReviewed"), item.get("url")
            if not all(isinstance(v, str) and v.strip() for v in (claim, rating, url)):
                continue
            if not url.startswith(("http://", "https://")):
                continue
            rows.append({"claimText": claim[:2000], "reviewRating": rating[:300], "reviewURL": url,
                         "reviewDatePublished": _date(item.get("datePublished"), latest)})
    return pd.DataFrame(rows, columns=["claimText", "reviewRating", "reviewURL", "reviewDatePublished"])


def new_rows(current: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Prepared rows whose (claim, url) is not in the index yet."""
    fresh = prepare(raw)
    if fresh.empty:
        return fresh
    seen = set(zip(current["claim"], current["url"]))
    keep = [pair not in seen for pair in zip(fresh["claim"], fresh["url"])]
    return fresh[keep].reset_index(drop=True)


def add_to_index(rows: pd.DataFrame, index: Path = INDEX_DIR, model=None) -> int:
    """Append rows. The previous files are kept in `previous/`; returns the new size."""
    meta = pd.read_parquet(index / "meta.parquet")
    emb = np.load(index / "embeddings.npy")
    if len(meta) != len(emb):
        raise ValueError(f"index files in {index} do not match; nothing was changed")
    added = embed_passages(model or _model(), rows["claim"])
    meta = pd.concat([meta, rows], ignore_index=True)
    emb = np.vstack([emb, added])

    with open(index / "embeddings.tmp", "wb") as f:
        np.save(f, emb)
    meta.to_parquet(index / "meta.tmp")
    (index / "previous").mkdir(exist_ok=True)
    for name in FILES:
        shutil.copy2(index / name, index / "previous" / name)
    os.replace(index / "embeddings.tmp", index / "embeddings.npy")
    os.replace(index / "meta.tmp", index / "meta.parquet")
    return len(meta)


def main() -> None:
    ap = argparse.ArgumentParser(description="Add new fact-checks to the claim index")
    ap.add_argument("--feed", type=Path, help="a downloaded feed file")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    raw = parse_feed(args.feed or download_feed())
    rows = new_rows(pd.read_parquet(INDEX_DIR / "meta.parquet"), raw)
    print(f"{len(raw):,} complete reviews in the feed, {len(rows):,} new")
    if len(rows):
        newest = max(rows["date"], default="")
        print(f"newest: {newest or 'unknown'}; ratings: {rows['verdict'].value_counts().to_dict()}")
    if args.dry_run or rows.empty:
        return
    print(f"index now has {add_to_index(rows):,} fact-checks. Restart the API to use them.")


if __name__ == "__main__":
    main()
