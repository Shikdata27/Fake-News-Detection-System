"""Turn the pipeline's `Result` into the public response. Presentation only: no verdict logic here.

An unknown assessment, reason or stance raises instead of being guessed.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date

from fakenews.service import schemas as s
from fakenews.service.pipeline import Evidence, Result

_VERDICTS = {
    "matches_debunked_claim": s.Verdict.rated_false,
    "matches_verified_true_claim": s.Verdict.rated_true,
    "mixed_evidence": s.Verdict.ratings_conflict,
    "inconclusive": s.Verdict.none,
    "no_fact_check_found": s.Verdict.none,
}
_MATCH = {
    "same": s.MatchType.same_wording,
    "possible": s.MatchType.possibly_related,
    "opposite": s.MatchType.may_contradict,
    "unclear": s.MatchType.unclear,
    "related": s.MatchType.related_topic,
    "unverified": s.MatchType.not_checked,
}
_RATING = {"false": s.RatingClass.false, "true": s.RatingClass.true,
           "mixed": s.RatingClass.mixed, "unknown": s.RatingClass.unrated}
# which same-wording ratings a verdict rests on
_SUPPORTS = {
    s.Verdict.rated_false: {s.RatingClass.false},
    s.Verdict.rated_true: {s.RatingClass.true},
    s.Verdict.ratings_conflict: {s.RatingClass.false, s.RatingClass.true},
    s.Verdict.none: set(),
}
WARNING_MESSAGES = {
    s.WarningCode.coverage: "Fact-check coverage is incomplete, especially for regional languages "
                            "and very recent events.",
    s.WarningCode.validator_unavailable: "The validation model is not available; no verdict can be given.",
    s.WarningCode.fact_checker_site: "This page comes from a fact-checking site; it likely debunks a "
                                     "claim rather than making one.",
    s.WarningCode.style_elevated: "The writing style resembles content from low-reliability publishers.",
    s.WarningCode.classifier_missing: "Style classifier not loaded.",
    s.WarningCode.text_too_short: "Text too short for a style analysis.",
    s.WarningCode.style_unsupported_language: "No style analysis: it only supports English and Hindi.",
    s.WarningCode.style_unrecognised_text: "No style analysis: too many words are unknown to the model.",
}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _published_on(value: str) -> str | None:
    found = _DATE.match(value or "")
    if not found:
        return None
    try:
        return date.fromisoformat(found.group()).isoformat()
    except ValueError:
        return None


def _evidence(e: Evidence, verdict: s.Verdict) -> s.FactCheckEvidence:
    match, rating_class = _MATCH[e.stance], _RATING[e.verdict]
    return s.FactCheckEvidence(
        type="fact_check",
        id="fc_" + hashlib.sha256((e.url or e.claim).encode("utf-8")).hexdigest()[:16],
        match=match,
        counts_toward_verdict=match == s.MatchType.same_wording and rating_class in _SUPPORTS[verdict],
        matched_text=e.query if match == s.MatchType.same_wording else None,
        fact_check=s.FactCheck(
            claim=e.claim, rating=(e.rating or "").strip() or None, rating_class=rating_class,
            publisher=e.publisher, url=e.url if e.url.startswith(("http://", "https://")) else None,
            language=e.lang, published_on=_published_on(e.date)),
        model_scores=s.ModelScores(similarity=e.score, agreement=e.entailment,
                                   contradiction=e.contradiction))


def _writing_style(res: Result) -> s.StyleScored | s.StyleUnavailable:
    c = res.classifier
    if c:
        return s.StyleScored(
            status="scored", band=c["band"], style_score=c["p_fake"],
            toward_fake=[s.StyleTerm(term=t, weight=w) for t, w in c["toward_fake"]],
            toward_credible=[s.StyleTerm(term=t, weight=w) for t, w in c["toward_credible"]],
            note=c["note"])
    known = {r.value for r in s.StyleUnavailableReason}
    return s.StyleUnavailable(status="unavailable",
                              reason=next(code for code in res.caveat_codes if code in known))


def to_response(res: Result, *, request_id: str, input_type: s.InputType, url: str | None,
                title: str | None, truncated: bool, meta: s.Meta) -> s.VerifyResponse:
    verdict = _VERDICTS[res.assessment]
    if verdict != s.Verdict.none:
        reason = s.ReasonCode.same_wording
    elif res.assessment == "no_fact_check_found":
        reason = s.ReasonCode.no_candidates
    else:
        reason = s.ReasonCode(res.reason)
    warnings = [s.ResponseWarning(code=c, message=WARNING_MESSAGES[s.WarningCode(c)])
                for c in res.caveat_codes]
    source = res.source
    return s.VerifyResponse(
        schema_version=s.SCHEMA_VERSION, request_id=request_id, verdict=verdict, reason=reason,
        message=res.summary,
        input=s.InputInfo(type=input_type, language=res.language, url=url or None,
                          title=title or None, truncated=truncated),
        evidence=[_evidence(e, verdict) for e in res.evidence],
        signals=s.Signals(
            source=s.SourceSignal(host=source["host"], label=source["label"], score=source["score"],
                                  note=source["note"]) if source else None,
            writing_style=_writing_style(res)),
        warnings=warnings, meta=meta)
