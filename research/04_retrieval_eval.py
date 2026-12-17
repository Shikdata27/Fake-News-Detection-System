"""Experiment 4: how far can a retrieved fact-check's verdict be trusted?

Queries : X-Fact claims (independent of the ClaimReview index; 25 languages).
Index   : ClaimReview (90k fact-checks, all verdicts).
Metric  : for the top-1 hit with cosine >= tau, does its (normalised) verdict equal the X-Fact
          label?  Reported as coverage (share of queries answered) vs verdict agreement, per
          threshold and for Hindi / English / other-Indian-language subsets.
          Same-publisher hits are excluded so we measure *re-use of other checkers' work*, not
          memorisation of the same article.

Run:  python research/04_retrieval_eval.py
Out:  results/retrieval_eval.json, results/fig_retrieval_curve.png
"""
from __future__ import annotations

import json
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fakenews.config import DATA_PROC, RESULTS
from fakenews.retrieval.index import ClaimIndex, _encode, _model

warnings.filterwarnings("ignore")
INDIAN = {"hi", "bn", "ta", "te", "ml", "mr", "gu", "kn", "pa", "ur"}
TAUS = [0.80, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96]
PER_LANG = 700


def main() -> None:
    q = pd.read_parquet(DATA_PROC / "xfact.parquet")
    q = pd.concat([g.sample(min(len(g), PER_LANG), random_state=0) for _, g in q.groupby("lang")])
    idx = ClaimIndex()
    model = _model()
    Q = np.vstack([_encode(model, q.text.tolist()[i:i + 2048], "query: ")
                   for i in range(0, len(q), 2048)]).astype("float32")
    S = Q @ idx.emb.T                                  # (n_q, n_index)
    # exclude hits from the *same fact-checking site* as the query to avoid trivial self-matches
    q_site = q.group.str.replace("xfact:", "", regex=False).str.replace(r"^www\.", "", regex=True)
    pub = idx.meta.publisher.str.replace(r"^www\.", "", regex=True).values
    top1 = np.empty(len(q), dtype=int)
    top1_s = np.empty(len(q), dtype="float32")
    for i in range(len(q)):
        s = S[i]
        cand = np.argpartition(-s, 20)[:20]
        cand = cand[np.argsort(-s[cand])]
        keep = [c for c in cand if q_site.iloc[i] not in pub[c] and pub[c] not in q_site.iloc[i]]
        c = keep[0] if keep else cand[0]
        top1[i], top1_s[i] = c, s[c]
    verdict = idx.meta.verdict.values[top1]
    y = q.y_fake.values
    pred = np.where(verdict == "false", 1, np.where(verdict == "true", 0, -1))

    def table(mask: np.ndarray) -> list[dict]:
        rows = []
        for tau in TAUS:
            sel = mask & (top1_s >= tau) & (pred >= 0)
            rows.append(dict(tau=tau, coverage=round(float((mask & (top1_s >= tau)).sum() / max(mask.sum(), 1)), 4),
                             n=int(sel.sum()),
                             agreement=round(float((pred[sel] == y[sel]).mean()), 4) if sel.sum() else None,
                             # "always answer false" - the bar a retrieval verdict must beat
                             always_false=round(float(y[sel].mean()), 4) if sel.sum() else None))
        return rows

    langs = q.lang.values
    groups = {"all": np.ones(len(q), bool), "hi": langs == "hi",
              "other_indian": np.isin(langs, list(INDIAN - {"hi"}))}
    res = {g: table(m) for g, m in groups.items() if m.sum()}
    res["_queries"] = {g: int(m.sum()) for g, m in groups.items()}
    (RESULTS / "retrieval_eval.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(figsize=(6.2, 4))
    for g in ("all", "hi", "other_indian"):
        if g in res:
            r = [x for x in res[g] if x["agreement"] is not None]
            ax.plot([x["coverage"] for x in r], [x["agreement"] for x in r], marker="o", label=f"{g} (n={res['_queries'][g]})")
    ax.set_xlabel("coverage (share of claims with a match >= tau)")
    ax.set_ylabel("verdict agreement with ground truth")
    ax.set_title("Reusing existing fact-checks: coverage vs agreement")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_retrieval_curve.png", dpi=160)
    for g in ("all", "hi", "other_indian"):
        if g in res:
            print(g, res["_queries"][g])
            for x in res[g]:
                print(f"   tau={x['tau']:.2f} coverage={x['coverage']:.3f} n={x['n']} "
                      f"agreement={x['agreement']} always_false={x['always_false']}")


if __name__ == "__main__":
    main()
