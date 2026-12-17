import type { HealthResponse, VerifyResponse } from "@/api/client";

export const ok: HealthResponse = {
  status: "ok", version: "0.2.0",
  components: { index: { ready: true, size: 89354, id: "x" }, validator: { ready: true }, style_classifier: { ready: true } },
};

export const ratedFalse: VerifyResponse = {
  schema_version: "1.0", request_id: "req-1", verdict: "rated_false", reason: "same_wording",
  message: "Matches a debunked claim.",
  input: { type: "text", language: "en", url: null, title: null, truncated: false },
  evidence: [{
    type: "fact_check", id: "fc_1", match: "same_wording", counts_toward_verdict: true,
    matched_text: "Hot water kills the virus",
    fact_check: {
      claim: "Hot water kills the virus <img src=x onerror=alert(1)>", rating: "False",
      rating_class: "false", publisher: "Example Checker", url: "https://example.org/fc",
      language: "en", published_on: "2020-04-01",
    },
    model_scores: { similarity: 0.97, agreement: 0.99, contradiction: 0.0 },
  }],
  signals: { source: null, writing_style: { status: "unavailable", reason: "text_too_short" } },
  warnings: [{ code: "coverage", message: "Coverage is incomplete." }],
  meta: {
    latency_ms: 10, app_version: "0.2.0", index_id: "x", index_size: 89354,
    retrieval_model: "e5", nli_model: "nli", nli_revision: "r", classifier_id: null,
  },
};

export const noMatch: VerifyResponse = {
  ...ratedFalse, verdict: "none", reason: "no_candidates", evidence: [], warnings: [],
};
