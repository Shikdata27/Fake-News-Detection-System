"""Experiment 2: in-dataset vs cross-dataset vs source-held-out performance.

For every language that has >= 2 usable datasets ("cells"), train on each cell's training split
and evaluate on every cell's held-out test split. The diagonal is the usual in-dataset number; the
off-diagonal is what a deployed system will actually experience.

Also reports, per dataset, random-split vs group-held-out (publisher / site) performance.

Run:  python research/02_transfer_matrix.py
Out:  results/transfer_matrix.json, results/within_vs_group.json, results/fig_transfer_*.png
"""
from __future__ import annotations

import json
import time
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fakenews.config import DATA_PROC, RESULTS
from fakenews.eval.metrics import evaluate
from fakenews.eval.splits import cap, group_split, has_both, random_split
from fakenews.models.baselines import char_tfidf_lr, fit_predict

warnings.filterwarnings("ignore")
CAP = 6000          # rows per cell, class-stratified
MIN_PER_CLASS = 60  # a cell needs this many of each class to be evaluated with AUROC


def cells(corpus: pd.DataFrame) -> dict[str, dict[str, pd.DataFrame]]:
    """{lang: {dataset: df}} for datasets with enough of both classes."""
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for (lang, ds), g in corpus.groupby(["lang", "dataset"]):
        if has_both(g, MIN_PER_CLASS):
            out.setdefault(lang, {})[ds] = g
    return {lang: d for lang, d in out.items() if len(d) >= 2}


def transfer(lang: str, parts: dict[str, pd.DataFrame]) -> dict:
    splits = {ds: random_split(cap(g, CAP)) for ds, g in parts.items()}
    res = {}
    for a in parts:
        t0 = time.time()
        model = char_tfidf_lr()
        tr = splits[a][0]
        model.fit([t[:2000] for t in tr.text], tr.y_fake)
        res[a] = {}
        for b in parts:
            te = splits[b][1]
            p = model.predict_proba([t[:2000] for t in te.text])[:, 1]
            res[a][b] = evaluate(te.y_fake, p)
        print(f"  [{lang}] train={a:<14} " + "  ".join(
            f"{b}:{res[a][b]['auroc']:.3f}" for b in parts) + f"   ({time.time() - t0:.0f}s)",
            flush=True)
    return res


def heatmap(lang: str, res: dict, metric: str = "auroc") -> None:
    names = list(res)
    M = np.array([[res[a][b][metric] for b in names] for a in names])
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(names), 1.4 + 1.1 * len(names)))
    im = ax.imshow(M, vmin=0.4, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("test dataset")
    ax.set_ylabel("train dataset")
    ax.set_title(f"{lang}: AUROC")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < 0.75 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS / f"fig_transfer_{lang}.png", dpi=160)
    plt.close(fig)


def within_vs_group(corpus: pd.DataFrame) -> dict:
    """Random vs group-held-out (publisher/site) evaluation, per dataset."""
    out = {}
    for ds, g in corpus.groupby("dataset"):
        if g.group.nunique() < 5 or not has_both(g, MIN_PER_CLASS):
            continue
        g = cap(g, 10_000)
        row = {}
        for name, splitter in [("random", random_split), ("group_held_out", group_split)]:
            try:
                tr, te = splitter(g)
            except ValueError:
                continue
            p = fit_predict(char_tfidf_lr(), tr.text, tr.y_fake, te.text)
            row[name] = evaluate(te.y_fake, p)
        out[ds] = row
        if len(row) == 2:
            print(f"  {ds:<14} random AUROC={row['random']['auroc']:.3f}  "
                  f"group-held-out AUROC={row['group_held_out']['auroc']:.3f}", flush=True)
    return out


def main() -> None:
    corpus = pd.read_parquet(DATA_PROC / "corpus.parquet")
    cs = cells(corpus)
    print("languages with >=2 usable datasets:",
          {lang: list(d) for lang, d in cs.items()}, flush=True)
    results = {}
    for lang, parts in sorted(cs.items(), key=lambda kv: -len(kv[1])):
        print(f"== {lang}", flush=True)
        results[lang] = transfer(lang, parts)
        heatmap(lang, results[lang])
    (RESULTS / "transfer_matrix.json").write_text(json.dumps(results, indent=1))

    print("== random vs group-held-out", flush=True)
    w = within_vs_group(corpus)
    (RESULTS / "within_vs_group.json").write_text(json.dumps(w, indent=1))


if __name__ == "__main__":
    main()
