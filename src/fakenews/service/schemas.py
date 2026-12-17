"""The public contract of the HTTP API (schema_version 1.0).

Response fields have no defaults on purpose: every field is always present (possibly null), so
clients generated from the OpenAPI document get non-optional types.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = "1.0"
MAX_TEXT = 20_000
MAX_URL = 2048


class Verdict(StrEnum):
    """What the system asserts. `none` means no verdict, not "true"."""

    rated_false = "rated_false"
    rated_true = "rated_true"
    ratings_conflict = "ratings_conflict"
    none = "none"


class ReasonCode(StrEnum):
    same_wording = "same_wording"                    # the only reason that carries a verdict
    possible_match = "possible_match"
    denial_detected = "denial_detected"
    conflicting_text = "conflicting_text"
    says_opposite = "says_opposite"
    rating_unclear = "rating_unclear"
    not_confirmed = "not_confirmed"
    no_candidates = "no_candidates"
    validator_unavailable = "validator_unavailable"


class MatchType(StrEnum):
    same_wording = "same_wording"
    possibly_related = "possibly_related"
    may_contradict = "may_contradict"
    unclear = "unclear"
    related_topic = "related_topic"
    not_checked = "not_checked"


class RatingClass(StrEnum):
    false = "false"
    true = "true"
    mixed = "mixed"
    unrated = "unrated"


class InputType(StrEnum):
    text = "text"
    url = "url"
    pdf = "pdf"


class SourceLabel(StrEnum):
    trusted = "trusted"
    flagged = "flagged"
    unknown = "unknown"
    fact_checker = "fact_checker"
    invalid = "invalid"


class StyleBand(StrEnum):
    low = "low"
    uncertain = "uncertain"
    elevated = "elevated"


class StyleUnavailableReason(StrEnum):
    classifier_missing = "classifier_missing"
    text_too_short = "text_too_short"
    style_unsupported_language = "style_unsupported_language"
    style_unrecognised_text = "style_unrecognised_text"


class WarningCode(StrEnum):
    coverage = "coverage"
    validator_unavailable = "validator_unavailable"
    fact_checker_site = "fact_checker_site"
    style_elevated = "style_elevated"
    classifier_missing = "classifier_missing"
    text_too_short = "text_too_short"
    style_unsupported_language = "style_unsupported_language"
    style_unrecognised_text = "style_unrecognised_text"


class ErrorCode(StrEnum):
    invalid_request = "invalid_request"
    input_too_long = "input_too_long"
    payload_too_large = "payload_too_large"
    url_not_allowed = "url_not_allowed"
    url_unreachable = "url_unreachable"
    url_not_article = "url_not_article"
    unsupported_file_type = "unsupported_file_type"
    pdf_unreadable = "pdf_unreadable"
    pdf_no_text = "pdf_no_text"
    not_found = "not_found"
    method_not_allowed = "method_not_allowed"
    rate_limited = "rate_limited"
    internal_error = "internal_error"
    service_not_ready = "service_not_ready"


# ------------------------------------------------------------------ request
class VerifyRequest(BaseModel):
    """`text`, `url` or both. With both, `text` is checked and `url` only rates the source."""

    text: str | None = Field(None, max_length=MAX_TEXT)
    url: str | None = Field(None, max_length=MAX_URL)

    @model_validator(mode="after")
    def _one_input(self):
        if not (self.text and self.text.strip()) and not self.url:
            raise ValueError("provide `text` or `url`")
        return self


# ------------------------------------------------------------------ response
class InputInfo(BaseModel):
    type: InputType
    language: str = Field(description="Detected ISO 639-1 code, or `und`")
    url: str | None
    title: str | None
    truncated: bool = Field(description="Only the first part of a long page or PDF was checked")


class FactCheck(BaseModel):
    """What the publisher wrote. Third-party text: never render it as markup."""

    claim: str
    rating: str | None = Field(description="The publisher's own words")
    rating_class: RatingClass
    publisher: str
    url: str | None
    language: str
    published_on: str | None = Field(description="YYYY-MM-DD", pattern=r"^\d{4}-\d{2}-\d{2}$")


class ModelScores(BaseModel):
    """Raw model outputs for research and debugging. None of them is a probability of truth."""

    similarity: float = Field(description="Topic similarity of the retrieval model")
    agreement: float | None
    contradiction: float | None


class FactCheckEvidence(BaseModel):
    type: Literal["fact_check"]
    id: str
    match: MatchType
    counts_toward_verdict: bool
    matched_text: str | None = Field(description="The user's sentence; only for `same_wording`")
    fact_check: FactCheck
    model_scores: ModelScores


class SourceSignal(BaseModel):
    """Reputation of the publisher's host. Says nothing about one article."""

    host: str | None
    label: SourceLabel
    score: int | None = Field(ge=0, le=100)
    note: str


class StyleTerm(BaseModel):
    term: str
    weight: float


class StyleScored(BaseModel):
    status: Literal["scored"]
    band: StyleBand
    style_score: float = Field(ge=0, le=1, description="Writing style, not a probability of falsehood")
    toward_fake: list[StyleTerm]
    toward_credible: list[StyleTerm]
    note: str


class StyleUnavailable(BaseModel):
    status: Literal["unavailable"]
    reason: StyleUnavailableReason


class Signals(BaseModel):
    """Context only. These never decide the verdict."""

    source: SourceSignal | None
    writing_style: Annotated[StyleScored | StyleUnavailable, Field(discriminator="status")]


class ResponseWarning(BaseModel):
    code: WarningCode
    message: str


class Meta(BaseModel):
    """Enough to tie a result to the code, data and models that produced it."""

    latency_ms: int
    app_version: str
    index_id: str | None = Field(description="Hash of the fact-check index files")
    index_size: int
    retrieval_model: str
    nli_model: str | None
    nli_revision: str | None
    classifier_id: str | None = Field(description="Hash of the style classifier file")


class VerifyResponse(BaseModel):
    schema_version: Literal["1.0"]
    request_id: str
    verdict: Verdict
    reason: ReasonCode
    message: str = Field(description="English. Clients should translate from `verdict` and `reason`")
    input: InputInfo
    evidence: list[FactCheckEvidence]
    signals: Signals
    warnings: list[ResponseWarning]
    meta: Meta

    @model_validator(mode="after")
    def _verdict_needs_same_wording(self):
        """The strict verdict rule is part of the contract."""
        has_verdict = self.verdict != Verdict.none
        if has_verdict != (self.reason == ReasonCode.same_wording):
            raise ValueError(f"verdict {self.verdict.value} cannot have reason {self.reason.value}")
        counted = [e for e in self.evidence if e.counts_toward_verdict]
        if has_verdict != bool(counted) or any(e.match != MatchType.same_wording for e in counted):
            raise ValueError("a verdict needs same-wording evidence, and only a verdict counts it")
        return self


# ------------------------------------------------------------------ latest articles
class LatestItem(BaseModel):
    """An article from a feed, checked when it was collected."""

    url: str
    source: str = Field(description="Name of the feed")
    title: str
    published_on: str | None = Field(description="YYYY-MM-DD, as the feed says")
    checked_at: str = Field(description="UTC, ISO 8601")
    result: VerifyResponse


class LatestResponse(BaseModel):
    items: list[LatestItem]


# ------------------------------------------------------------------ errors and health
class ErrorDetail(BaseModel):
    field: str
    problem: str


class ErrorBody(BaseModel):
    code: ErrorCode
    message: str
    request_id: str
    details: list[ErrorDetail] | None


class ErrorResponse(BaseModel):
    error: ErrorBody


class IndexStatus(BaseModel):
    ready: bool
    size: int
    id: str | None


class ComponentStatus(BaseModel):
    ready: bool


class Components(BaseModel):
    index: IndexStatus
    validator: ComponentStatus
    style_classifier: ComponentStatus


class HealthResponse(BaseModel):
    """`degraded`: answers, but cannot give verdicts. `unavailable` (HTTP 503): cannot answer."""

    status: Literal["ok", "degraded", "unavailable"]
    version: str
    components: Components
