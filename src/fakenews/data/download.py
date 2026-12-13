"""Fetch raw datasets into data/raw/. Everything here is idempotent and seeded.

Sources (all public, see docs/DATASHEET.md for licences / caveats):
  HF  maitry30/Multilingual_Fake_News_Detection          hi gu mr te   (fact-check vs news)
  HF  hrshihab/BanFakeNews-2.0                            bn            (BanFakeNews 2.0)
  HF  necrosyth/hindi-social-media-hostility-detection    hi            (Constraint@AAAI'21)
  HF  community-datasets/urdu_fake_news                   ur
  HF  utahnlp/x-fact                                      25 languages  (claims)
  HF  SinclairSchneider/datacommons_org_factcheck         90k ClaimReview records (global)
  HF  andyP/fake_news_en_opensources                      20 GB; we sample (domain-labelled)
  ISOT Fake.csv / True.csv                                en            (place in data/raw/isot/)
"""
from __future__ import annotations

import csv
import random
import re
import shutil
from pathlib import Path

from fakenews.config import DATA_RAW, ROOT, SEED

HF_DATASETS = [
    "maitry30/Multilingual_Fake_News_Detection",
    "hrshihab/BanFakeNews-2.0",
    "necrosyth/hindi-social-media-hostility-detection",
    "community-datasets/urdu_fake_news",
    "utahnlp/x-fact",
    "SinclairSchneider/datacommons_org_factcheck",
]

OPENSOURCES_REPO = "andyP/fake_news_en_opensources"
OPENSOURCES_FILE = "opensources_fake_news_cleaned.csv"
OPENSOURCES_SAMPLE = DATA_RAW / "opensources_sample.parquet"


def local_dir(repo_id: str) -> Path:
    return DATA_RAW / repo_id.replace("/", "__")


def download_hf(repo_id: str) -> Path:
    from huggingface_hub import snapshot_download

    out = local_dir(repo_id)
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(out))
    return out


def ensure_isot() -> Path:
    """ISOT is a manual download (Kaggle / UVic). Accept the legacy location in the repo root."""
    dst = DATA_RAW / "isot"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("Fake.csv", "True.csv"):
        if not (dst / name).exists():
            legacy = ROOT / name
            if legacy.exists():
                shutil.copy2(legacy, dst / name)
            else:
                raise FileNotFoundError(f"Place ISOT {name} in {dst}")
    return dst


_TYPES = ("fake|conspiracy|bias|political|rumor|unreliable|unknown|clickbait|satire|junksci|"
          "reliable|hate|state")
_RECORD_START = re.compile(rb"\n(\d+),(?:" + _TYPES.encode() + rb"),")


def sample_opensources(n_chunks: int = 140, chunk_bytes: int = 3_000_000,
                       seed: int = SEED, force: bool = False) -> Path:
    """Randomly sample byte-ranges of the 20 GB OpenSources/FakeNewsCorpus CSV.

    Streaming the whole file is impractical; random byte offsets give a domain-diverse sample
    (the file is blocked by domain). Each chunk is re-synchronised to a record boundary and its
    final (possibly truncated) record is dropped.
    """
    import pandas as pd
    import requests
    from huggingface_hub import hf_hub_url

    if OPENSOURCES_SAMPLE.exists() and not force:
        return OPENSOURCES_SAMPLE
    csv.field_size_limit(10**9)
    url = hf_hub_url(OPENSOURCES_REPO, OPENSOURCES_FILE, repo_type="dataset")
    total = int(requests.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])
    rng = random.Random(seed)
    offsets = sorted(rng.randrange(1_000, total - chunk_bytes) for _ in range(n_chunks))
    header = ["id", "type", "domain", "scraped_at", "url", "authors", "title", "content"]
    rows: list[list[str]] = []
    for i, off in enumerate(offsets):
        r = requests.get(url, headers={"Range": f"bytes={off}-{off + chunk_bytes}"}, timeout=120)
        buf = r.content
        m = _RECORD_START.search(buf)
        if not m:
            continue
        text = buf[m.start() + 1:].decode("utf-8", "ignore")
        try:
            parsed = list(csv.reader(text.splitlines(keepends=True)))
        except csv.Error:
            continue
        good = [p for p in parsed[:-1] if len(p) == len(header)]
        rows.extend(good)
        print(f"  chunk {i + 1}/{n_chunks}: +{len(good)} rows (total {len(rows)})", flush=True)
    df = pd.DataFrame(rows, columns=header).drop_duplicates("id")
    df.to_parquet(OPENSOURCES_SAMPLE)
    return OPENSOURCES_SAMPLE


def download_all(with_opensources: bool = True) -> None:
    ensure_isot()
    for repo in HF_DATASETS:
        if not local_dir(repo).exists() or not any(local_dir(repo).rglob("*.*")):
            print(f"downloading {repo} ...", flush=True)
            download_hf(repo)
    if with_opensources:
        print("sampling OpenSources ...", flush=True)
        sample_opensources()
