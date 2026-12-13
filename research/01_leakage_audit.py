"""Experiment 1: how much of the reported accuracy is dataset artifact?

Trains the *same* model (TF-IDF + linear classifier) under progressively stricter
protocols and records accuracy, so the effect of each flaw is isolated:

  P0  original protocol    : no dedup, random split, raw text
  P1  + deduplication      : exact-duplicate texts removed before splitting
  P2  + drop empty texts   : rows with no body text removed
  P3  + scrub source cues  : Reuters dateline / publisher strings / URLs / handles removed
  P4  trivial baselines    : single-feature rules (no ML) that should not be able to win

Run:  python research/01_leakage_audit.py
Out:  results/leakage_audit.json
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42


# --------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    fake = pd.read_csv(ROOT / "Fake.csv").assign(label=0)
    true = pd.read_csv(ROOT / "True.csv").assign(label=1)
    df = pd.concat([fake, true], ignore_index=True)
    df["text"] = df["text"].fillna("").astype(str)
    return df


DATELINE = re.compile(r"^\s*[A-Z][A-Za-z .,'/\-]{1,60}?\(\s*Reuters\s*\)\s*[-–—]*\s*")
SOURCE_PATTERNS = [
    re.compile(r"\(?\s*Reuters\s*\)?", re.I),
    re.compile(r"https?://\S+|www\.\S+", re.I),
    re.compile(r"pic\.twitter\.com/\S+", re.I),
    re.compile(r"@\w+"),
    re.compile(r"\b(21st century wire|featured image|image via|photo by|getty images?|"
               r"screenshot|video|watch)\b", re.I),
    re.compile(r"\b(Thomson Reuters|Our Standards: The Thomson Reuters Trust Principles)\b", re.I),
]


def scrub(text: str) -> str:
    text = DATELINE.sub("", text)
    for pat in SOURCE_PATTERNS:
        text = pat.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------- model
def make_vec() -> TfidfVectorizer:
    return TfidfVectorizer(stop_words="english", max_df=0.7, max_features=50_000,
                           ngram_range=(1, 2), sublinear_tf=True)


def run(df: pd.DataFrame, name: str, clf_name: str = "logreg") -> dict:
    t0 = time.time()
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["label"])
    vec = make_vec()
    Xtr, Xte = vec.fit_transform(tr["text"]), vec.transform(te["text"])
    clf = (LogisticRegression(max_iter=2000, C=10) if clf_name == "logreg"
           else SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0,
                                  max_iter=1000, random_state=SEED))  # == PassiveAggressive-I
    clf.fit(Xtr, tr["label"])
    pred = clf.predict(Xte)
    # exact-text overlap between train and test = direct memorisation opportunity
    leak = te["text"].isin(set(tr["text"])).mean()
    names = np.array(vec.get_feature_names_out())
    coef = clf.coef_[0]
    res = dict(
        protocol=name, model=clf_name, n_train=len(tr), n_test=len(te),
        accuracy=round(accuracy_score(te["label"], pred), 4),
        macro_f1=round(f1_score(te["label"], pred, average="macro"), 4),
        test_rows_seen_in_train=round(float(leak), 4),
        top_fake_terms=names[np.argsort(coef)[:15]].tolist(),
        top_real_terms=names[np.argsort(coef)[-15:][::-1]].tolist(),
        seconds=round(time.time() - t0, 1),
    )
    print(f"{name:<34}{clf_name:<8} acc={res['accuracy']:.4f}  F1={res['macro_f1']:.4f}  "
          f"test-in-train={res['test_rows_seen_in_train']:.1%}")
    return res


def trivial_baselines(df: pd.DataFrame) -> list[dict]:
    out = []
    te = df.sample(frac=0.2, random_state=SEED)
    rules = {
        "rule: text contains 'Reuters'": te["text"].str.contains("Reuters", regex=False).astype(int),
        "rule: subject in {politicsNews, worldnews}": te["subject"].isin(["politicsNews", "worldnews"]).astype(int),
        "rule: text is non-empty & has dateline": te["text"].str[:120].str.contains(r"\(Reuters\)").astype(int),
    }
    for name, pred in rules.items():
        acc = accuracy_score(te["label"], pred)
        print(f"{name:<44} acc={acc:.4f}   (no machine learning)")
        out.append(dict(protocol="P4 " + name, accuracy=round(acc, 4)))
    return out


# --------------------------------------------------------------------------- main
def main() -> None:
    raw = load()
    stats = dict(
        rows=len(raw), fake=int((raw.label == 0).sum()), real=int((raw.label == 1).sum()),
        exact_duplicate_rows=int(raw.duplicated(["text"]).sum()),
        duplicate_pct_fake=round(float(raw[raw.label == 0].duplicated("text").mean()), 4),
        duplicate_pct_real=round(float(raw[raw.label == 1].duplicated("text").mean()), 4),
        empty_text_fake=int(((raw.label == 0) & (raw.text.str.strip() == "")).sum()),
        empty_text_real=int(((raw.label == 1) & (raw.text.str.strip() == "")).sum()),
        reuters_in_first120_real=round(float(raw[raw.label == 1].text.str[:120].str.contains("Reuters").mean()), 4),
        reuters_in_first120_fake=round(float(raw[raw.label == 0].text.str[:120].str.contains("Reuters").mean()), 4),
        cross_class_exact_overlap=len(set(raw[raw.label == 0].text) & set(raw[raw.label == 1].text)),
    )
    print("DATASET STATS", json.dumps(stats, indent=2), sep="\n")

    results = []
    print("\nPROTOCOLS")
    for clf in ("passive_aggressive", "logreg"):
        results.append(run(raw, "P0 original (raw, no dedup)", clf))
        d1 = raw.drop_duplicates("text")
        results.append(run(d1, "P1 + exact dedup", clf))
        d2 = d1[d1.text.str.strip().str.len() > 0]
        results.append(run(d2, "P2 + drop empty text", clf))
        d3 = d2.assign(text=d2.text.map(scrub))
        d3 = d3[d3.text.str.len() > 50].drop_duplicates("text")
        results.append(run(d3, "P3 + scrub source cues", clf))

    print("\nTRIVIAL BASELINES")
    base = trivial_baselines(raw)

    (OUT / "leakage_audit.json").write_text(json.dumps(
        dict(dataset=stats, protocols=results, trivial_baselines=base), indent=2))
    print(f"\nwrote {OUT / 'leakage_audit.json'}")


if __name__ == "__main__":
    main()
