"""Experiment 3: leave-one-dataset-out (LODO) + calibration, for the priority languages (en, hi).

For each held-out dataset H in a language pool: train on the *other* datasets of that language,
fit Platt scaling on a source-held-out slice of the training data, test on H.
Reports AUROC / macro-F1 / ECE, with and without calibration, plus the in-dataset reference.

Run:  python research/03_lodo_calibration.py
Out:  results/lodo_calibration.json
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from fakenews.config import DATA_PROC, RESULTS
from fakenews.eval.metrics import evaluate
from fakenews.eval.splits import cap, group_split, has_both, random_split
from fakenews.models.credibility import CredibilityModel

warnings.filterwarnings("ignore")
CAP_TRAIN, CAP_TEST, MIN_CLASS = 5000, 4000, 60
POOLS = {"en": ["isot", "opensources", "xfact", "claimreview"],
         "hi": ["indic_news", "constraint_hi", "xfact", "claimreview"]}


def calib_split(train: pd.DataFrame):
    """Hold out ~20% of *groups* (publishers) for calibration when groups exist."""
    try:
        return group_split(train, test_size=0.2)
    except ValueError:
        return random_split(train, test_size=0.2)


def run_pool(lang: str, names: list[str], corpus: pd.DataFrame, exclude_factcheck: bool) -> dict:
    cells = {n: corpus[(corpus.dataset == n) & (corpus.lang == lang)] for n in names}
    cells = {n: c for n, c in cells.items() if len(c) and has_both(c, MIN_CLASS)}
    out = {}
    for held in cells:
        others = [n for n in cells if n != held]
        if exclude_factcheck:
            others = [n for n in others if cells[n].semantics.iloc[0] != "factcheck"]
        if not others:
            continue
        train = pd.concat([cap(cells[n], CAP_TRAIN) for n in others])
        fit, cal = calib_split(train)
        test = random_split(cap(cells[held], CAP_TEST))[1]
        t0 = time.time()
        m = CredibilityModel().fit(fit.text, fit.y_fake, cal.text, cal.y_fake)
        p_cal = m.predict_proba_fake(test.text)
        raw = 1 / (1 + np.exp(-m.decision(test.text)))
        # in-dataset reference: train on held-out dataset's own train split
        tr_in, te_in = random_split(cap(cells[held], CAP_TRAIN))
        ref = CredibilityModel().fit(tr_in.text, tr_in.y_fake)
        ref_m = evaluate(te_in.y_fake, ref.predict_proba_fake(te_in.text))
        out[held] = dict(train_on=others, in_dataset=ref_m,
                         lodo_raw=evaluate(test.y_fake, raw),
                         lodo_calibrated=evaluate(test.y_fake, p_cal))
        print(f"  [{lang}] held-out={held:<13} train={others}\n"
              f"      in-dataset AUROC={ref_m['auroc']:.3f} | LODO AUROC="
              f"{out[held]['lodo_calibrated']['auroc']:.3f}  F1={out[held]['lodo_calibrated']['macro_f1']:.3f}"
              f" | ECE raw={out[held]['lodo_raw']['ece']:.3f} -> calibrated="
              f"{out[held]['lodo_calibrated']['ece']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return out


def main() -> None:
    corpus = pd.read_parquet(DATA_PROC / "corpus.parquet")
    res = {}
    for lang, names in POOLS.items():
        for excl in (True,):  # fact-check-write-up datasets are not "content" labels: leave them out
            print(f"== {lang} (exclude_factcheck={excl})", flush=True)
            res[f"{lang}|exclude_factcheck={excl}"] = run_pool(lang, names, corpus, excl)
    (RESULTS / "lodo_calibration.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
