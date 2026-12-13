"""Strong, fast, script-agnostic baselines.

Character n-gram TF-IDF needs no tokeniser, so one pipeline covers Devanagari, Bengali, Tamil,
Telugu, Arabic-script, Latin, CJK ... alike - the right default for a many-language product.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MAX_CHARS = 2000  # truncating long articles keeps training fast and removes late boilerplate


def truncate(texts, n: int = MAX_CHARS):
    return [t[:n] for t in texts]


def char_tfidf_lr(C: float = 4.0, max_features: int = 300_000, ngram=(2, 5)) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, min_df=3,
                                  max_features=max_features, sublinear_tf=True, dtype="float32")),
        ("clf", LogisticRegression(C=C, max_iter=1000, class_weight="balanced", solver="liblinear")),
    ])


def word_tfidf_lr(C: float = 10.0, max_features: int = 200_000) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.7, sublinear_tf=True,
                                  max_features=max_features, dtype="float32")),
        ("clf", LogisticRegression(C=C, max_iter=1000, class_weight="balanced", solver="liblinear")),
    ])


def fit_predict(model: Pipeline, train_texts, y_train, test_texts):
    """Fit on train, return P(fake) on test."""
    model.fit(truncate(train_texts), y_train)
    return model.predict_proba(truncate(test_texts))[:, 1]
