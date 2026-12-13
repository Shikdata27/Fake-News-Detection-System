"""Train the shipped style classifier (en + hi) and the OpenSources domain flag list.

Training data: only datasets whose label is about the *content/source of the text itself*
(isot, opensources, claimreview, xfact, constraint_hi). Fact-check write-ups (indic_news) are
excluded: their label means "debunk article", not "fake article".
Platt calibration uses a publisher-held-out slice, as in experiment 3.

Run:  python research/05_train_credibility.py
Out:  models/credibility.joblib, models/source_flags.json
"""
from __future__ import annotations

import json

import joblib
import pandas as pd

from fakenews.config import DATA_PROC, DATA_RAW, MODELS
from fakenews.eval.metrics import evaluate
from fakenews.eval.splits import cap, group_split
from fakenews.models.credibility import CredibilityModel

USE = {"en": ["isot", "opensources", "claimreview", "xfact"], "hi": ["constraint_hi", "xfact", "claimreview"]}
CAP = 6000


def main() -> None:
    corpus = pd.read_parquet(DATA_PROC / "corpus.parquet")
    parts = []
    for lang, names in USE.items():
        for n in names:
            c = corpus[(corpus.dataset == n) & (corpus.lang == lang)]
            if c.y_fake.nunique() == 2 and c.y_fake.value_counts().min() >= 50:
                parts.append(cap(c, CAP))
                print(f"using {n}/{lang}: {len(parts[-1])} rows")
    train = pd.concat(parts)
    fit, cal = group_split(train, test_size=0.2)
    model = CredibilityModel().fit(fit.text, fit.y_fake, cal.text, cal.y_fake)
    print("calibration-slice metrics (publisher-held-out):",
          evaluate(cal.y_fake, model.predict_proba_fake(cal.text)))
    joblib.dump(model, MODELS / "credibility.joblib", compress=3)

    os_df = pd.read_parquet(DATA_RAW / "opensources_sample.parquet")
    flags = (os_df[os_df["type"].isin(["fake", "conspiracy", "junksci", "rumor"])]
             .groupby("domain")["type"].agg(lambda s: s.value_counts().index[0]).to_dict())
    (MODELS / "source_flags.json").write_text(json.dumps(flags, indent=1), encoding="utf-8")
    print(f"saved model + {len(flags)} flagged domains")


if __name__ == "__main__":
    main()
