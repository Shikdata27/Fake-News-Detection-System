"""Build the harmonised corpus + datasheet.

    python -m fakenews.data.build [--skip-download] [--only isot,xfact,...]

Outputs
    data/processed/<dataset>.parquet   one file per source (schema = fakenews.config.SCHEMA)
    data/processed/corpus.parquet      all sources, globally de-duplicated
    results/datasheet.json             per-dataset statistics used in the paper's Table 1
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from fakenews.config import DATA_PROC, RESULTS
from fakenews.data.loaders import LOADERS
from fakenews.text import text_hash


def build(only: list[str] | None = None) -> pd.DataFrame:
    frames, sheet = [], {}
    for name, fn in LOADERS.items():
        if only and name not in only:
            continue
        t0 = time.time()
        df = fn()
        n_raw = len(df)
        df["hash"] = df["text"].map(text_hash)
        df = df.drop_duplicates("hash").reset_index(drop=True)
        df["uid"] = [f"{name}:{i}" for i in range(len(df))]
        df.to_parquet(DATA_PROC / f"{name}.parquet")
        sheet[name] = dict(
            rows_raw=n_raw, rows=len(df), dup_removed=n_raw - len(df),
            pct_fake=round(float(df.y_fake.mean()), 4),
            langs=df.lang.value_counts().head(12).to_dict(),
            level=df.level.iloc[0], semantics=df.semantics.iloc[0],
            n_groups=int(df.group.nunique()),
            median_chars=int(df.text.str.len().median()),
            countries=df.country.fillna("NA").value_counts().head(5).to_dict(),
        )
        frames.append(df)
        print(f"{name:<14} rows={len(df):>7,}  fake={df.y_fake.mean():.1%}  "
              f"langs={df.lang.nunique():>2}  groups={df.group.nunique():>4}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    corpus = pd.concat(frames, ignore_index=True)
    before = len(corpus)
    corpus = corpus.drop_duplicates("hash").reset_index(drop=True)  # cross-dataset duplicates
    sheet["_global"] = dict(rows=len(corpus), cross_dataset_dups_removed=before - len(corpus),
                            langs=int(corpus.lang.nunique()))
    corpus.to_parquet(DATA_PROC / "corpus.parquet")
    (RESULTS / "datasheet.json").write_text(json.dumps(sheet, indent=2, ensure_ascii=False))
    print(f"\ncorpus: {len(corpus):,} rows, {corpus.lang.nunique()} languages "
          f"(removed {before - len(corpus)} cross-dataset duplicates)")
    return corpus


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if not a.skip_download:
        from fakenews.data.download import download_all
        download_all()
    build([s for s in a.only.split(",") if s] or None)
