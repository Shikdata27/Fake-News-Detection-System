"""Verification pipeline: evidence (fact-check retrieval) > source reputation > classifier signal.

Principles, each backed by an experiment in research/:
  * Retrieved fact-checks are the strongest signal; the classifier is a weak, calibrated hint
    (about 0.70 AUROC on unseen publishers) and can only ever *raise a flag*, never clear an item.
  * "No fact-check found" is not "true". The system never outputs a "real news" verdict.
  * Every answer carries caveats so the user knows what was and was not checked.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib

from fakenews.config import MODELS
from fakenews.retrieval.index import INDEX_DIR, ClaimIndex
from fakenews.service.source import SourceInfo, score_source
from fakenews.text import detect_lang, normalize

# Thresholds on e5 cosine similarity, from results/retrieval_eval.json (experiment 4):
# below 0.90 retrieved verdicts were no better than always answering "false" (0.84 vs 0.83 at
# 0.88); at 0.90 +3.4 pts, at 0.92 +10 pts (0.99 vs 0.89).
T_STRONG = 0.92   # near-identical claim
T_MATCH = 0.90    # same claim, probably reworded / translated
MAX_CLAIMS = 8
MODEL_FILE = MODELS / "credibility.joblib"

_SENT = re.compile(r"(?<=[.!?।॥])\s+|\n+")


_CLAUSE = re.compile(r"[,;:—–]|\baccording to\b|\bclaims? that\b|\bsaid that\b|\bthat\b"
                     r"|कि|दावा", re.I)
MAX_QUERIES = 16


def split_claims(text: str, title: str = "", max_n: int = MAX_CLAIMS) -> list[str]:
    """Candidate check-worthy snippets: the title plus the longest declarative sentences."""
    sents = [s.strip() for s in _SENT.split(normalize(text)) if 25 <= len(s.strip()) <= 400]
    # prefer early, substantive sentences (leads carry the claim)
    scored = sorted(enumerate(sents), key=lambda kv: -(min(len(kv[1]), 200) - 0.5 * kv[0]))
    picked = [s for _, s in sorted(scored[:max_n], key=lambda kv: kv[0])]
    if title and len(title) >= 15:
        picked.insert(0, normalize(title))
    return picked[:max_n] if picked else [normalize(text)[:300]]


def claim_queries(snippets: list[str], max_q: int = MAX_QUERIES) -> list[str]:
    """Add short clause-level variants of long snippets.

    The similarity threshold was calibrated on short claims (median ~80 chars). Long sentences
    carry attribution filler ("according to a viral WhatsApp message ...") that lowers cosine
    similarity to the same claim, so we also query with the individual clauses.
    """
    out: list[str] = []
    for s in snippets:
        out.append(s)
        if len(s) > 110:
            out.extend(c.strip(" ,;:—–") for c in _CLAUSE.split(s)
                       if 30 <= len(c.strip(" ,;:—–")) <= 160)
    seen, uniq = set(), []
    for q in out:
        if q not in seen:
            seen.add(q)
            uniq.append(q)
    return uniq[:max_q]


def _how(e: "Evidence") -> str:
    return "Nearly identical to" if e.strength == "strong" else "Similar to"


@dataclass
class Evidence:
    query: str
    score: float
    claim: str
    rating: str
    verdict: str
    publisher: str
    url: str
    lang: str
    date: str
    strength: str  # strong | match


@dataclass
class Result:
    language: str
    assessment: str
    summary: str
    evidence: list[Evidence] = field(default_factory=list)
    source: dict | None = None
    classifier: dict | None = None
    caveats: list[str] = field(default_factory=list)
    caveat_codes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class Verifier:
    def __init__(self, index_dir: Path = INDEX_DIR, model_file: Path = MODEL_FILE):
        self.index = ClaimIndex(index_dir)
        self.model = joblib.load(model_file) if model_file.exists() else None

    # ------------------------------------------------------------------ evidence
    def _evidence(self, snippets: list[str], k: int = 3) -> list[Evidence]:
        seen, out = set(), []
        queries = claim_queries(snippets)
        for q, hits in zip(queries, self.index.search_many(queries, k=k, min_score=T_MATCH)):
            for h in hits:
                if h.url in seen:
                    continue
                seen.add(h.url)
                out.append(Evidence(q, round(h.score, 3), h.claim, h.rating, h.verdict,
                                    h.publisher, h.url, h.lang, h.date,
                                    "strong" if h.score >= T_STRONG else "match"))
        return sorted(out, key=lambda e: -e.score)[:5]

    # ------------------------------------------------------------------ classifier
    def _classify(self, text: str) -> dict | None:
        if self.model is None or len(text) < 200:
            return None
        p = float(self.model.predict_proba_fake([text])[0])
        band = "elevated" if p >= 0.70 else "low" if p <= 0.30 else "uncertain"
        attr = self.model.explain(text, top=6)
        return {
            "p_fake": round(p, 3), "band": band,
            "toward_fake": [(a.term, round(a.contribution, 3)) for a in attr["toward_fake"]],
            "toward_credible": [(a.term, round(a.contribution, 3)) for a in attr["toward_credible"]],
            "note": "Style/content signal learned from labelled datasets; weak on unseen publishers.",
        }

    # ------------------------------------------------------------------ main
    def verify(self, text: str, url: str | None = None, title: str = "") -> Result:
        text = normalize(text)
        lang = detect_lang(text[:800])
        ev = self._evidence(split_claims(text, title))
        src: SourceInfo = score_source(url)
        clf = self._classify(text)

        false_ev = [e for e in ev if e.verdict == "false"]
        true_ev = [e for e in ev if e.verdict == "true"]
        if false_ev and true_ev and abs(false_ev[0].score - true_ev[0].score) < 0.03:
            assess, summary = "mixed_evidence", "Fact-checks disagree about similar claims."
        elif false_ev:
            e = false_ev[0]
            assess = "matches_debunked_claim"
            summary = (f"{_how(e)} a claim rated '{e.rating}' by {e.publisher}: "
                       f"“{e.claim[:140]}” (similarity {e.score:.2f}). "
                       "Check that it is really the same claim.")
        elif true_ev:
            e = true_ev[0]
            assess = "matches_verified_true_claim"
            summary = (f"{_how(e)} a claim rated '{e.rating}' by {e.publisher}: "
                       f"“{e.claim[:140]}” (similarity {e.score:.2f}).")
        else:
            assess = "no_fact_check_found"
            summary = ("No matching fact-check was found. This does NOT mean the content is true; "
                       "check the source and look for corroboration.")

        caveats = ["Fact-check coverage is incomplete, especially for regional languages and "
                   "very recent events."]
        codes = ["coverage"]
        if src.label == "fact_checker":
            caveats.append("This page comes from a fact-checking site; it likely debunks a claim "
                           "rather than making one.")
            codes.append("fact_checker_site")
        if clf and clf["band"] == "elevated" and assess == "no_fact_check_found":
            summary += " The writing style resembles content from low-reliability publishers."
            codes.append("style_elevated")
        if clf is None:
            caveats.append("Text too short for a style analysis." if self.model
                           else "Style classifier not loaded.")
            codes.append("text_too_short" if self.model else "classifier_missing")
        return Result(language=lang, assessment=assess, summary=summary, evidence=ev,
                      source=asdict(src) if url else None, classifier=clf, caveats=caveats,
                      caveat_codes=codes)
