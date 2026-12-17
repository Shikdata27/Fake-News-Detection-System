"""Multilingual fact-check retrieval ("has this claim already been checked?").

Index  : every ClaimReview record (all verdicts, all languages) embedded with
         intfloat/multilingual-e5-small (384-d, 100 languages, cross-lingual).
Search : cosine similarity (embeddings are L2-normalised -> dot product), brute force in numpy.
         90k x 384 float16 is ~70 MB, so exact search takes a few ms; no vector DB is needed yet.

    python -m fakenews.retrieval.index build     # one-off, ~15-30 min on CPU
"""
from __future__ import annotations

import hashlib
import sys
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from fakenews.config import MODELS
from fakenews.data.loaders import claimreview_raw, normalise_rating
from fakenews.text import detect_lang, normalize

MODEL_NAME = "intfloat/multilingual-e5-small"
INDEX_DIR = MODELS / "claim_index"
MAX_TOKENS = 96  # claims are short; this triples throughput vs the 512 default


@dataclass
class Hit:
    score: float
    claim: str
    rating: str
    verdict: str          # false | true | mixed | unknown  (normalised)
    publisher: str
    url: str
    lang: str
    date: str


def _model():
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(MODEL_NAME, device="cpu")
    m.max_seq_length = MAX_TOKENS
    return m


def _encode(model, texts: list[str], prefix: str, batch_size: int = 128) -> np.ndarray:
    return model.encode([prefix + t for t in texts], batch_size=batch_size,
                        normalize_embeddings=True, show_progress_bar=False).astype("float16")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw ClaimReview columns -> index metadata. Used by the full build and by updates."""
    claim = df["claimText"].fillna("").map(normalize)
    df = df.assign(claim=claim)
    df = df[df["claim"].str.len() >= 15].drop_duplicates(["claim", "reviewURL"]).reset_index(drop=True)
    publisher = df["reviewURL"].str.extract(r"https?://(?:www\.)?([^/]+)")[0]
    return pd.DataFrame({
        "claim": df["claim"], "rating": df["reviewRating"].fillna(""),
        "verdict": df["reviewRating"].map(normalise_rating),
        "publisher": publisher.fillna(""), "url": df["reviewURL"].fillna(""),
        "lang": df["claim"].map(detect_lang),
        "date": df["reviewDatePublished"].fillna("").astype(str),
    })


def embed_passages(model, claims: pd.Series) -> np.ndarray:
    # length-sorted batches avoid padding waste
    order = np.argsort(claims.str.len().values)
    emb = np.zeros((len(claims), model.get_sentence_embedding_dimension()), dtype="float16")
    t0, B = time.time(), 4096
    for s in range(0, len(order), B):
        idx = order[s:s + B]
        emb[idx] = _encode(model, claims.iloc[idx].tolist(), "passage: ")
        done = min(s + B, len(order))
        print(f"  {done:,}/{len(order):,}  {time.time() - t0:.0f}s", flush=True)
    return emb


def build_index(out: Path = INDEX_DIR, limit: int | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    df = claimreview_raw()
    if limit:
        df = df.head(limit)
    meta = prepare(df)
    np.save(out / "embeddings.npy", embed_passages(_model(), meta["claim"]))
    meta.to_parquet(out / "meta.parquet")
    return out


class ClaimIndex:
    def __init__(self, path: Path = INDEX_DIR):
        self.path = path
        self.emb = np.load(path / "embeddings.npy").astype("float32")
        self.meta = pd.read_parquet(path / "meta.parquet")
        if len(self.meta) != len(self.emb):   # an interrupted update must not mix up claims
            raise ValueError(f"index files in {path} do not match; restore them from {path}/previous")
        self._model = None

    @cached_property
    def index_id(self) -> str:
        """Short hash of the index files, so a result can be tied to the data that produced it."""
        digest = hashlib.sha256()
        for name in ("embeddings.npy", "meta.parquet"):
            with open(self.path / name, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    digest.update(chunk)
        return digest.hexdigest()[:16]

    def embed_query(self, text: str) -> np.ndarray:
        if self._model is None:
            self._model = _model()
        return _encode(self._model, [normalize(text)], "query: ").astype("float32")[0]

    def warmup(self) -> None:
        self.embed_query("warm up")

    def _hits(self, scores: np.ndarray, k: int, min_score: float,
              lang: str | None) -> list[Hit]:
        if lang:
            scores = np.where(self.meta["lang"].values == lang, scores, -1.0)
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        out = []
        for i in top:
            if scores[i] < min_score:
                continue
            r = self.meta.iloc[i]
            out.append(Hit(float(scores[i]), r.claim, r.rating, r.verdict, r.publisher, r.url,
                           r.lang, r.date))
        return out

    def search(self, query: str, k: int = 5, min_score: float = 0.0,
               lang: str | None = None) -> list[Hit]:
        return self._hits(self.emb @ self.embed_query(query), k, min_score, lang)

    def search_many(self, queries: list[str], k: int = 3, min_score: float = 0.0) -> list[list[Hit]]:
        """One batched embedding pass for all queries, then exact search for each."""
        if self._model is None:
            self._model = _model()
        Q = _encode(self._model, [normalize(q) for q in queries], "query: ").astype("float32")
        S = Q @ self.emb.T
        return [self._hits(S[i], k, min_score, None) for i in range(len(queries))]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
        print("built", build_index(limit=lim))
