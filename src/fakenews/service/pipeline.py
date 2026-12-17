"""Verification pipeline: evidence (retrieval + validation) > source reputation > classifier signal.

Principles, each backed by an experiment in research/:
  * Similarity only *finds* candidate fact-checks, and the NLI step in stance.py only says whether
    they *seem* to agree. A verdict is asserted only when the user's wording matches the checked
    claim (claim_match.py), nothing in the text disputes it, and the model sees no contradiction.
    Everything else the model accepts is shown as a "possibly related" fact-check.
  * Validated fact-checks are the strongest signal; the classifier is a weak, calibrated hint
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
from fakenews.service.claim_match import disputes, identical_part
from fakenews.service.source import SourceInfo, score_source
from fakenews.service.stance import T_CONTRA, NliScorer, judge
from fakenews.text import detect_lang, normalize

# Thresholds on e5 cosine similarity. They select *candidates* and say nothing about agreement:
# a claim and its negation are equally similar.
T_STRONG = 0.92   # very close wording / topic
T_MATCH = 0.90    # minimum to be considered at all
MAX_CANDIDATES = 10   # validated per request (NLI is the slow step on CPU)
MAX_EVIDENCE = 5
CLASSIFIER_LANGS = {"en", "hi"}   # the style classifier was trained on these two only
MIN_KNOWN_WORDS = 0.60            # 99% of real en/hi documents in the corpus are above this
MAX_CLAIMS = 8
MODEL_FILE = MODELS / "credibility.joblib"

STYLE_REASONS = {
    "classifier_missing": "Style classifier not loaded.",
    "text_too_short": "Text too short for a style analysis.",
    "style_unsupported_language": "No style analysis: it only supports English and Hindi.",
    "style_unrecognised_text": "No style analysis: too many words are unknown to the model.",
}

# Hindi text often has no space after the danda.
_SENT = re.compile(r"(?<=[।॥])\s*|(?<=[.!?])\s+")
MIN_WORDS = 3         # shorter fragments carry no checkable claim
MAX_SENTENCE = 400    # longer sentences are cut into overlapping windows
WINDOW, OVERLAP = 300, 100

# Devanagari letters and vowel signs, without the danda. \b cannot be used: it sees a boundary
# before a vowel sign, so "कि" would also match inside किसान.
_DEVA = "\u0900-\u0963\u0966-\u097f"
_CLAUSE = re.compile(r"[,;:—–]|\baccording to\b|\bclaims? that\b|\bsaid that\b|\bthat\b"
                     rf"|(?<![{_DEVA}])(?:कि|दावा)(?![{_DEVA}])", re.I)
MAX_QUERIES = 16


def split_sentences(text: str) -> list[str]:
    """Every sentence of `text`; line breaks also end a sentence."""
    return [s.strip() for line in str(text or "").split("\n")
            for s in _SENT.split(normalize(line)) if s.strip()]


def _windows(sentence: str, max_n: int) -> list[str]:
    """Cut a very long sentence into overlapping pieces on word boundaries, keeping its end."""
    words = [w[i:i + WINDOW] for w in sentence.split() for i in range(0, len(w), WINDOW)]
    out, start = [], 0
    while start < len(words):
        end, size = start, 0
        while end < len(words) and size + len(words[end]) <= WINDOW:
            size += len(words[end]) + 1
            end += 1
        out.append(" ".join(words[start:end]))
        if end == len(words):
            break
        back, size = end, 0
        while back - 1 > start and size < OVERLAP:
            back -= 1
            size += len(words[back]) + 1
        start = back
    if len(out) > max_n:   # spread the picks, always keeping the first and the last piece
        out = [out[round(i * (len(out) - 1) / (max_n - 1))] for i in range(max_n)]
    return out


def split_claims(text: str, title: str = "", max_n: int = MAX_CLAIMS) -> list[str]:
    """Candidate check-worthy snippets: the title plus the longest sentences."""
    sents = []
    for s in split_sentences(text):
        if len(s) > MAX_SENTENCE:
            sents.extend(_windows(s, max_n))
        elif len(s.split()) >= MIN_WORDS:
            sents.append(s)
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
    strength: str  # strong | match  (similarity band only)
    stance: str = "unverified"   # same | possible | opposite | unclear | related | unverified
    entailment: float | None = None      # NLI model scores, not probabilities of truth
    contradiction: float | None = None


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
    reason: str | None = None   # why the assessment is "inconclusive"

    def to_dict(self) -> dict:
        return asdict(self)


def _quote(e: Evidence) -> str:
    return f"{e.publisher} (rated '{e.rating}'): “{e.claim[:140]}”"


def assess_evidence(ev: list[Evidence], dispute: str | None = None) -> tuple[str, str, str | None]:
    """Map validated evidence to (assessment, summary, reason).

    Only stance == "same" (matching wording) supports a verdict. `dispute` withholds it:
    "denial_detected" (denial words) or "conflicting_text" (the model sees a contradiction
    elsewhere in the text, which it also does for some unrelated lines).
    """
    if any(e.stance == "unverified" for e in ev):
        return ("inconclusive",
                "Fact-checks on a similar topic were found, but the validation model is not "
                "available, so they could not be compared with your text.",
                "validator_unavailable")
    if dispute == "conflicting_text":
        return ("inconclusive",
                "Your text contains the wording of a fact-checked claim, but another part of it "
                "may dispute that claim, so no verdict is applied. Read the fact-check below.",
                dispute)
    if dispute:
        return ("inconclusive",
                "Your text appears to deny or dispute a claim, so no verdict is applied to it. "
                "Read the fact-checks below to see what each one checked.",
                dispute)
    same = [e for e in ev if e.stance == "same"]
    false_ev = [e for e in same if e.verdict == "false"]
    true_ev = [e for e in same if e.verdict == "true"]
    if false_ev and true_ev:
        return "mixed_evidence", "Fact-checks of this claim gave different ratings.", None
    if false_ev:
        return ("matches_debunked_claim",
                f"A fact-check of this claim rated it false. Checked by {_quote(false_ev[0])}.", None)
    if true_ev:
        return ("matches_verified_true_claim",
                f"A fact-check of this claim rated it true. Checked by {_quote(true_ev[0])}.", None)
    if same:
        return ("inconclusive",
                f"A fact-check of this claim by {_quote(same[0])} does not give a clear "
                "true or false verdict.",
                "rating_unclear")
    possible = [e for e in ev if e.stance == "possible"]
    if possible:
        return ("inconclusive",
                f"Possibly related fact-check: {_quote(possible[0])}. It could not be established "
                "that it checks the same claim as your text. Compare them before relying on it.",
                "possible_match")
    if any(e.stance == "opposite" for e in ev):
        return ("inconclusive",
                "Your text appears to say the opposite of a fact-checked claim. This does NOT mean "
                "your text is true.",
                "says_opposite")
    if ev:
        return ("inconclusive",
                "Fact-checks on a similar topic were found, but none was confirmed to be about "
                "the same claim as your text. This does NOT mean the content is true or false.",
                "not_confirmed")
    return ("no_fact_check_found",
            "No matching fact-check was found. This does NOT mean the content is true; "
            "check the source and look for corroboration.",
            None)


class Verifier:
    def __init__(self, index_dir: Path = INDEX_DIR, model_file: Path = MODEL_FILE, *,
                 index=None, scorer=None):
        self.index = index if index is not None else ClaimIndex(index_dir)
        self.model = joblib.load(model_file) if model_file and model_file.exists() else None
        self.scorer = scorer if scorer is not None else NliScorer()

    def warmup(self) -> None:
        self.index.warmup()
        _ = self.scorer.available

    # ------------------------------------------------------------------ evidence
    def _evidence(self, snippets: list[str], sentences: list[str],
                  k: int = 5) -> tuple[list[Evidence], str | None]:
        """Return (evidence, why a verdict must be withheld, if it must)."""
        queries = claim_queries(snippets)
        found: dict[str, tuple] = {}   # url -> (best hit, best query, all queries that hit it)
        for q, hits in zip(queries, self.index.search_many(queries, k=k, min_score=T_MATCH)):
            for h in hits:
                key = h.url or h.claim
                if key not in found:
                    found[key] = (h, q, [q])
                    continue
                best, best_q, qs = found[key]
                qs.append(q)
                if h.score > best.score:
                    found[key] = (h, q, qs)
        top = sorted(found.values(), key=lambda v: -v[0].score)[:MAX_CANDIDATES]
        stances = judge(self.scorer, snippets, [(h.claim, qs) for h, _, qs in top])
        out, denial, conflict = [], False, False
        for (h, q, _), st in zip(top, stances):
            label, query = st.label, q
            if label != "unverified":
                exact = identical_part(sentences, h.claim)
                contradicted = st.contradiction >= T_CONTRA
                if exact:
                    query = exact
                    label = "unclear" if contradicted else "same"
                elif label == "same":
                    label = "possible"   # the model agrees, but identity is not established
                if exact or label in ("possible", "opposite", "unclear"):
                    denial = denial or disputes(sentences, h.claim)
                conflict = conflict or bool(exact and contradicted)
            out.append(Evidence(query, round(h.score, 3), h.claim, h.rating, h.verdict, h.publisher,
                                h.url, h.lang, h.date, "strong" if h.score >= T_STRONG else "match",
                                label, st.entailment, st.contradiction))
        order = {"same": 0, "possible": 1, "opposite": 2, "unclear": 3, "related": 4, "unverified": 4}
        dispute = "denial_detected" if denial else "conflicting_text" if conflict else None
        return sorted(out, key=lambda e: (order[e.stance], -e.score))[:MAX_EVIDENCE], dispute

    # ------------------------------------------------------------------ classifier
    def _known_words(self, text: str) -> float:
        analyze = self.model.word.build_analyzer()
        tokens = [t for t in analyze(text[:2000]) if " " not in t]
        vocab = self.model.word.vocabulary_
        return sum(t in vocab for t in tokens) / len(tokens) if tokens else 0.0

    def _classify(self, text: str, lang: str) -> tuple[dict | None, str | None]:
        """Return (style signal, None) or (None, reason code why it cannot be given)."""
        if self.model is None:
            return None, "classifier_missing"
        if len(text) < 200:
            return None, "text_too_short"
        if lang not in CLASSIFIER_LANGS:
            return None, "style_unsupported_language"
        if self._known_words(text) < MIN_KNOWN_WORDS:
            return None, "style_unrecognised_text"
        p = float(self.model.predict_proba_fake([text])[0])
        band = "elevated" if p >= 0.70 else "low" if p <= 0.30 else "uncertain"
        attr = self.model.explain(text, top=6)
        return {
            "p_fake": round(p, 3), "band": band,
            "toward_fake": [(a.term, round(a.contribution, 3)) for a in attr["toward_fake"]],
            "toward_credible": [(a.term, round(a.contribution, 3)) for a in attr["toward_credible"]],
            "note": "Writing-style score. It is NOT the probability that the text is false; it is "
                    "weak and poorly calibrated on unseen publishers.",
        }, None

    # ------------------------------------------------------------------ main
    def verify(self, text: str, url: str | None = None, title: str = "") -> Result:
        raw, text = text, normalize(text)
        lang = detect_lang(text[:800])
        # line breaks matter for splitting, so both helpers get the text before normalising
        sentences = [*split_sentences(raw), text, *([normalize(title)] if title else [])]
        ev, dispute = self._evidence(split_claims(raw, title), sentences)
        src: SourceInfo = score_source(url)
        clf, clf_reason = self._classify(text, lang)
        assess, summary, reason = assess_evidence(ev, dispute)

        caveats = ["Fact-check coverage is incomplete, especially for regional languages and "
                   "very recent events."]
        codes = ["coverage"]
        if any(e.stance == "unverified" for e in ev):
            caveats.append("The validation model is not available; no verdict can be given.")
            codes.append("validator_unavailable")
        if src.label == "fact_checker":
            caveats.append("This page comes from a fact-checking site; it likely debunks a claim "
                           "rather than making one.")
            codes.append("fact_checker_site")
        if clf and clf["band"] == "elevated" and assess in ("no_fact_check_found", "inconclusive"):
            summary += " The writing style resembles content from low-reliability publishers."
            codes.append("style_elevated")
        if clf_reason:
            caveats.append(STYLE_REASONS[clf_reason])
            codes.append(clf_reason)
        return Result(language=lang, assessment=assess, summary=summary, evidence=ev,
                      source=asdict(src) if url else None, classifier=clf, caveats=caveats,
                      caveat_codes=codes, reason=reason)
