"""Calibrated, explainable text-credibility classifier (language-agnostic).

Design choices (each addresses a failure mode found in research/01-02):
  * word(1,2) + char_wb(3,5) TF-IDF  -> works for Indic scripts without a tokenizer;
    the word part keeps explanations human-readable.
  * Indic-safe token pattern          -> sklearn's default \\w+ splits Devanagari/Tamil/... words at
    combining vowel signs, producing garbage "words".
  * Platt scaling fitted on a *source-held-out* calibration split, so the reported probability
    reflects performance on unseen publishers instead of in-distribution over-confidence.
  * Output is a risk score, not truth: callers should combine it with retrieved fact-checks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# split on whitespace and common (incl. Devanagari danda) punctuation, keep combining marks
TOKEN_PATTERN = r"[^\s\.,;:!?\"'()\[\]{}।॥|\-–—/\\<>=+*#@%^&~`]+"
MAX_CHARS = 2000


@dataclass
class Attribution:
    term: str
    contribution: float   # tfidf * coef, in log-odds units; > 0 pushes toward "fake"


class CredibilityModel:
    def __init__(self, C: float = 4.0, max_word: int = 150_000, max_char: int = 250_000):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.8, sublinear_tf=True,
                                    token_pattern=TOKEN_PATTERN, lowercase=True,
                                    max_features=max_word, dtype="float32")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                    sublinear_tf=True, max_features=max_char, dtype="float32")
        self.clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced",
                                      solver="liblinear")
        self.platt = LogisticRegression(C=1e6, max_iter=200)
        self.n_word_ = 0

    @staticmethod
    def _prep(texts):
        return [t[:MAX_CHARS] for t in texts]

    def _X(self, texts, fit=False):
        texts = self._prep(texts)
        if fit:
            W, Ch = self.word.fit_transform(texts), self.char.fit_transform(texts)
            self.n_word_ = W.shape[1]
        else:
            W, Ch = self.word.transform(texts), self.char.transform(texts)
        return sparse.hstack([W, Ch], format="csr")

    def fit(self, texts, y, calib_texts=None, calib_y=None):
        self.clf.fit(self._X(texts, fit=True), np.asarray(y))
        if calib_texts is not None:
            z = self.clf.decision_function(self._X(calib_texts)).reshape(-1, 1)
            self.platt.fit(z, np.asarray(calib_y))
        return self

    def decision(self, texts) -> np.ndarray:
        return self.clf.decision_function(self._X(texts))

    def predict_proba_fake(self, texts) -> np.ndarray:
        z = self.decision(texts).reshape(-1, 1)
        if hasattr(self.platt, "coef_"):
            return self.platt.predict_proba(z)[:, 1]
        return 1 / (1 + np.exp(-z[:, 0]))

    def explain(self, text: str, top: int = 8) -> dict[str, list[Attribution]]:
        """Top word n-grams pushing toward fake / toward credible for this text."""
        W = self.word.transform(self._prep([text]))
        coef = self.clf.coef_[0][: self.n_word_]
        contrib = W.multiply(coef).tocoo()
        names = self.word.get_feature_names_out()
        items = sorted(((names[j], float(v)) for j, v in zip(contrib.col, contrib.data)),
                       key=lambda kv: kv[1])
        return {
            "toward_credible": [Attribution(t, c) for t, c in items[:top] if c < 0],
            "toward_fake": [Attribution(t, c) for t, c in items[::-1][:top] if c > 0],
        }
