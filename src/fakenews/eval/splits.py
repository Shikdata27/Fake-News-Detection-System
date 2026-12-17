"""Splitting protocols. The point of this module: *how you split decides what you measure*.

random_split   : i.i.d. rows. Optimistic whenever rows share a source/template (the usual default).
group_split    : whole groups (e.g. publisher domains) are held out together.
cross_dataset  : train on dataset A, test on dataset B (distribution shift in source+time+topic).
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from fakenews.config import SEED


def random_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    tr, te = train_test_split(df, test_size=test_size, random_state=seed, stratify=df["y_fake"])
    return tr, te


def group_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED, max_tries: int = 50):
    """Hold out whole `group`s. Retries until both classes appear in train and test."""
    gss = GroupShuffleSplit(n_splits=max_tries, test_size=test_size, random_state=seed)
    for tr_i, te_i in gss.split(df, df["y_fake"], df["group"]):
        tr, te = df.iloc[tr_i], df.iloc[te_i]
        if tr["y_fake"].nunique() == 2 and te["y_fake"].nunique() == 2:
            return tr, te
    raise ValueError("could not build a group split with both classes on both sides")


def has_both(df: pd.DataFrame, min_per_class: int = 50) -> bool:
    vc = df["y_fake"].value_counts()
    return len(vc) == 2 and vc.min() >= min_per_class


def cap(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Class-stratified subsample to at most n rows (keeps the class ratio)."""
    if len(df) <= n:
        return df
    frac = n / len(df)
    parts = [g.sample(max(1, int(round(len(g) * frac))), random_state=seed)
             for _, g in df.groupby("y_fake")]
    return pd.concat(parts).sample(frac=1, random_state=seed)
