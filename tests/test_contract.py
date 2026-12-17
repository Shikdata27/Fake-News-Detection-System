"""The API contract: every verdict, reason, match type and error code. No models or index needed."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from fakenews.service import api, contract, fetch, openapi, web
from fakenews.service import schemas as s
from fakenews.service.pipeline import STYLE_REASONS
from fakes import FakeIndex, FakeScorer, hit, verifier

ROOT = Path(__file__).resolve().parents[1]
CLAIM = "Drinking hot water cures the coronavirus"
ORIGIN = "http://localhost:5173"


class Agrees(FakeScorer):
    def score(self, pairs):
        return [(0.99, 0.0) for _ in pairs]


@pytest.fixture
def serve(monkeypatch):
    """Return a factory for a client around a stand-in verifier."""
    monkeypatch.setattr(api, "_state", {})
    monkeypatch.setattr(api, "_hits", {})

    def make(*hits, scorer=None, origins=(ORIGIN,)):
        v = verifier(list(hits), scorer or Agrees())
        if not hits:
            v.index.meta = ["an unrelated entry"]   # a loaded index that returns nothing
        api._state["verifier"] = v
        return TestClient(api.create_app(list(origins)), raise_server_exceptions=False)

    return make


def matches_schema(body, name):
    jsonschema = pytest.importorskip("jsonschema")
    document = openapi.document()
    jsonschema.Draft202012Validator(
        {"$ref": f"#/components/schemas/{name}", "components": document["components"]}).validate(body)


def post(client, text):
    r = client.post("/v1/verify", json={"text": text})
    assert r.status_code == 200, r.text
    matches_schema(r.json(), "VerifyResponse")
    assert r.json()["request_id"] == r.headers["x-request-id"]
    return r.json()


# ------------------------------------------------------------------ verdicts, reasons, matches
CASES = {   # reason: (text, hits, scorer, verdict, match of the first evidence)
    "same_wording": (CLAIM, [hit(CLAIM)], None, "rated_false", "same_wording"),
    "possible_match": ("People say hot water gets rid of it.", [hit(CLAIM)], None, "none",
                       "possibly_related"),
    "denial_detected": (CLAIM + ". This is false.", [hit(CLAIM)], None, "none", "same_wording"),
    "conflicting_text": (CLAIM + ". Scientists disagree entirely.", [hit(CLAIM)],
                         FakeScorer((CLAIM, CLAIM, 0.99, 0.0), ("Scientists", CLAIM, 0.0, 0.9)),
                         "none", "unclear"),
    "says_opposite": ("Hot water never cures it.", [hit(CLAIM)],
                      FakeScorer(("Hot water never", CLAIM, 0.0, 0.99)), "none", "may_contradict"),
    "rating_unclear": (CLAIM, [hit(CLAIM, "mixed")], None, "none", "same_wording"),
    "not_confirmed": ("Something else about water.", [hit(CLAIM)], FakeScorer(), "none",
                      "related_topic"),
    "no_candidates": (CLAIM, [], None, "none", None),
    "validator_unavailable": (CLAIM, [hit(CLAIM)], FakeScorer(available=False), "none", "not_checked"),
}


def test_the_table_covers_every_reason_and_match_type():
    assert set(CASES) == {r.value for r in s.ReasonCode}
    assert {c[4] for c in CASES.values()} - {None} == {m.value for m in s.MatchType}


@pytest.mark.parametrize("reason", CASES)
def test_every_reason_code(serve, reason):
    text, hits, scorer, verdict, match = CASES[reason]
    j = post(serve(*hits, scorer=scorer), text)
    assert (j["verdict"], j["reason"]) == (verdict, reason)
    assert (j["evidence"][0]["match"] if j["evidence"] else None) == match
    assert any(e["counts_toward_verdict"] for e in j["evidence"]) == (verdict != "none")


@pytest.mark.parametrize("hits,verdict", [
    ([hit(CLAIM, "true")], "rated_true"),
    ([hit(CLAIM), hit(CLAIM + "!", "true")], "ratings_conflict"),
])
def test_the_other_verdicts(serve, hits, verdict):
    j = post(serve(*hits), CLAIM)
    assert (j["verdict"], j["reason"]) == (verdict, "same_wording")
    assert all(e["counts_toward_verdict"] for e in j["evidence"])
    assert {v.value for v in s.Verdict} == {"none", "rated_false", "rated_true", "ratings_conflict"}


def test_evidence_separates_the_publisher_from_the_model(serve):
    e = post(serve(hit(CLAIM, url="https://checker.example/1")), CLAIM + ".")["evidence"][0]
    assert e["type"] == "fact_check" and e["matched_text"] == CLAIM + "."
    assert e["fact_check"] == {"claim": CLAIM, "rating": "False", "rating_class": "false",
                               "publisher": "checker.example", "url": "https://checker.example/1",
                               "language": "en", "published_on": "2024-01-01"}
    assert set(e["model_scores"]) == {"similarity", "agreement", "contradiction"}
    assert e["id"] == post(serve(hit(CLAIM, url="https://checker.example/1")), CLAIM)["evidence"][0]["id"]


def test_missing_rating_and_date_are_null(serve):
    empty = hit(CLAIM)
    empty.rating, empty.date, empty.url = "", "", ""
    fc = post(serve(empty), CLAIM)["evidence"][0]["fact_check"]
    assert fc["rating"] is None and fc["published_on"] is None and fc["url"] is None


def test_matched_text_is_only_given_for_same_wording(serve):
    assert post(serve(hit(CLAIM)), "Water gets rid of it, people say.")["evidence"][0]["matched_text"] is None


def test_signals_warnings_and_input(serve):
    client = serve(hit(CLAIM))
    j = client.post("/v1/verify", json={"text": CLAIM, "url": "https://www.bbc.com/news/1"}).json()
    assert j["input"] == {"type": "text", "language": "en", "url": "https://www.bbc.com/news/1",
                          "title": None, "truncated": False}
    assert j["signals"]["source"]["label"] == "trusted"
    assert j["signals"]["writing_style"] == {"status": "unavailable", "reason": "classifier_missing"}
    assert [w["code"] for w in j["warnings"]] == ["coverage", "classifier_missing"]
    assert all(w["message"] for w in j["warnings"])


def test_every_warning_the_pipeline_can_give_has_a_code_and_message():
    assert set(STYLE_REASONS) == {r.value for r in s.StyleUnavailableReason}
    assert set(contract.WARNING_MESSAGES) == set(s.WarningCode)


def test_url_input_reports_title_and_truncation(serve, monkeypatch):
    article = fetch.Article("https://example.com/final", "A headline", "The government said that the water is safe to drink. " * 500)
    monkeypatch.setattr(api, "fetch_article", lambda url: article)
    j = serve().post("/v1/verify", json={"url": "https://example.com/a"}).json()
    assert j["input"] == {"type": "url", "language": "en", "url": "https://example.com/final",
                          "title": "A headline", "truncated": True}


def test_meta_identifies_data_and_models(serve):
    client = serve(hit(CLAIM))
    api._state["verifier"].index.index_id = "abc123"
    meta = post(client, CLAIM)["meta"]
    assert meta["index_id"] == "abc123" and meta["index_size"] == 1 and meta["app_version"]
    assert meta["retrieval_model"] == "intfloat/multilingual-e5-small" and meta["classifier_id"] is None


def test_index_id_follows_the_index_files(tmp_path):
    import numpy as np
    import pandas as pd

    from fakenews.retrieval.index import ClaimIndex

    np.save(tmp_path / "embeddings.npy", np.zeros((1, 4), dtype="float16"))
    pd.DataFrame({"claim": ["a"]}).to_parquet(tmp_path / "meta.parquet")
    first = ClaimIndex(tmp_path).index_id
    assert first == ClaimIndex(tmp_path).index_id and len(first) == 16
    pd.DataFrame({"claim": ["b"]}).to_parquet(tmp_path / "meta.parquet")
    assert ClaimIndex(tmp_path).index_id != first


@pytest.mark.parametrize("change", [
    {"reason": "possible_match"},                      # verdict without same wording
    {"verdict": "none"},                               # reason "same_wording" without a verdict
    {"evidence": []},                                  # verdict without evidence
])
def test_the_contract_itself_rejects_an_unsupported_verdict(serve, change):
    good = post(serve(hit(CLAIM)), CLAIM)
    s.VerifyResponse.model_validate(good)
    with pytest.raises(ValidationError):
        s.VerifyResponse.model_validate({**good, **change})


def test_possible_matches_cannot_be_counted(serve):
    good = post(serve(hit(CLAIM)), CLAIM)
    good["evidence"][0]["match"] = "possibly_related"
    with pytest.raises(ValidationError):
        s.VerifyResponse.model_validate(good)


def test_an_unknown_internal_value_is_an_error_not_a_guess():
    result = verifier([], FakeScorer()).verify(CLAIM)
    result.assessment = "looks_real"
    with pytest.raises(KeyError):
        contract.to_response(result, request_id="r", input_type=s.InputType.text, url=None, title=None,
                             truncated=False, meta=None)


# ------------------------------------------------------------------ PDF
def make_pdf(*pages):
    """A minimal PDF with one Helvetica text block per page (ASCII)."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        objects.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        lines = " T* ".join(f"({line}) Tj" for line in text.split("\n") if line)
        stream = f"BT /F1 12 Tf 14 TL 72 720 Td {lines} ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def encrypted_pdf():
    from io import BytesIO

    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(BytesIO(make_pdf("secret text"))))
    writer.encrypt("password", algorithm="RC4-128")
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def upload(client, data, name="news.pdf"):
    return client.post("/v1/verify/pdf", files={"file": (name, data, "application/pdf")})


def test_pdf_text_is_checked(serve):
    claim = "Drinking hot water every fifteen minutes cures the coronavirus"
    r = upload(serve(hit(claim)), make_pdf(claim))
    assert r.status_code == 200, r.text
    matches_schema(r.json(), "VerifyResponse")
    assert r.json()["input"]["type"] == "pdf" and r.json()["input"]["truncated"] is False
    assert r.json()["verdict"] == "rated_false"


def test_pdf_line_wrapping_does_not_split_a_sentence(serve):
    claim = "Drinking hot water every fifteen minutes cures the coronavirus"
    r = upload(serve(hit(claim)), make_pdf("Drinking hot water every fifteen\nminutes cures the coronavirus"))
    assert r.json()["verdict"] == "rated_false"


def test_long_pdf_is_reported_as_truncated(serve):
    pages = [f"This is page number {i} of a long report about water." for i in range(31)]
    assert upload(serve(), make_pdf(*pages)).json()["input"]["truncated"] is True


def test_the_file_name_is_not_trusted(serve):
    r = upload(serve(), b"MZ\x90\x00 not a pdf", name="report.pdf")
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_file_type"


def test_malformed_upload_is_an_invalid_request(serve):
    r = serve().post("/v1/verify/pdf", content=b"--x\r\nbroken",
                     headers={"Content-Type": "multipart/form-data; boundary=y"})
    assert r.status_code in (400, 422) and r.json()["error"]["code"] == "invalid_request"


# ------------------------------------------------------------------ errors
def _boom(*args, **kwargs):
    raise RuntimeError("a secret internal detail")


def _no_dns(*args, **kwargs):
    raise OSError("no such host")


def _verify(client, **body):
    return client.post("/v1/verify", json=body)


ERRORS = {
    "invalid_request": lambda c, m: _verify(c),
    "input_too_long": lambda c, m: _verify(c, text="x" * 20_001),
    "payload_too_large": lambda c, m: c.post("/v1/verify", content=b"x" * 300_000,
                                             headers={"Content-Type": "application/json"}),
    "url_not_allowed": lambda c, m: _verify(c, url="http://127.0.0.1/"),
    "url_unreachable": lambda c, m: (m.setattr(fetch.socket, "getaddrinfo", _no_dns),
                                     _verify(c, url="https://no-such-host.example.com/"))[1],
    "url_not_article": lambda c, m: (m.setattr(fetch, "download", lambda url: (url, "<html></html>")),
                                     _verify(c, url="https://example.com/"))[1],
    "unsupported_file_type": lambda c, m: upload(c, b"plain text"),
    "pdf_unreadable": lambda c, m: upload(c, b"%PDF-1.4\nnot really a pdf"),
    "pdf_no_text": lambda c, m: upload(c, make_pdf("")),
    "not_found": lambda c, m: c.get("/nope"),
    "method_not_allowed": lambda c, m: c.get("/v1/verify"),
    "rate_limited": lambda c, m: (m.setattr(api, "RATE_PER_MIN", 0), _verify(c, text=CLAIM))[1],
    "internal_error": lambda c, m: (m.setattr(FakeIndex, "search_many", _boom),
                                    _verify(c, text=CLAIM))[1],
    "service_not_ready": lambda c, m: (api._state.clear(), _verify(c, text=CLAIM))[1],
}


def test_the_table_covers_every_error_code():
    assert set(ERRORS) == {c.value for c in s.ErrorCode} == {c.value for c in web.STATUS}


@pytest.mark.parametrize("code", ERRORS)
def test_every_error_code(serve, monkeypatch, code):
    client = serve(hit(CLAIM))
    r = ERRORS[code](client, monkeypatch)
    assert r.status_code == web.STATUS[s.ErrorCode(code)], r.text
    matches_schema(r.json(), "ErrorResponse")
    error = r.json()["error"]
    assert error["code"] == code and error["message"]
    assert error["request_id"] == r.headers["x-request-id"]
    assert "secret internal detail" not in r.text and "Traceback" not in r.text


def test_password_protected_pdf(serve):
    r = upload(serve(), encrypted_pdf())
    assert r.json()["error"]["code"] == "pdf_unreadable" and "Password" in r.json()["error"]["message"]


@pytest.mark.parametrize("data", [b"%PDF-" + b"0" * 5_000_001, b"%PDF-" + b"0" * 6_000_000])
def test_oversized_pdf(serve, data):
    assert upload(serve(), data).json()["error"]["code"] == "payload_too_large"


def test_oversized_body_without_a_declared_length(serve):
    r = serve().post("/v1/verify", content=(b"x" * 100_000 for _ in range(4)),
                     headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"


def test_rate_limit_says_when_to_retry(serve, monkeypatch):
    monkeypatch.setattr(api, "RATE_PER_MIN", 1)
    client = serve(hit(CLAIM))
    assert _verify(client, text=CLAIM).status_code == 200
    r = upload(client, make_pdf("x"))   # the limit is shared by both endpoints
    assert r.status_code == 429 and 1 <= int(r.headers["retry-after"]) <= 60


def test_errors_do_not_echo_the_input(serve):
    assert "zzzz" not in _verify(serve(), text="z" * 20_001).text


# ------------------------------------------------------------------ health
@pytest.mark.parametrize("scorer,status,validator", [
    (FakeScorer(), "ok", True), (FakeScorer(available=False), "degraded", False)])
def test_health(serve, scorer, status, validator):
    r = serve(hit(CLAIM), scorer=scorer).get("/health")
    matches_schema(r.json(), "HealthResponse")
    assert r.status_code == 200 and r.json()["status"] == status
    assert r.json()["components"]["validator"] == {"ready": validator}


def test_a_failed_start_is_visible_instead_of_crashing(monkeypatch):
    monkeypatch.setattr(api, "_state", {})
    monkeypatch.setattr(api, "_hits", {})
    monkeypatch.setattr(api, "Verifier", _boom)
    with TestClient(api.create_app([])) as client:
        r = client.get("/health")
        assert r.status_code == 503 and r.json()["status"] == "unavailable"
        matches_schema(r.json(), "HealthResponse")
        assert _verify(client, text=CLAIM).json()["error"]["code"] == "service_not_ready"


# ------------------------------------------------------------------ CORS
def allow(response):
    return response.headers.get("access-control-allow-origin")


def test_only_listed_origins_are_allowed(serve):
    client = serve()
    assert allow(client.get("/health", headers={"Origin": ORIGIN})) == ORIGIN
    assert allow(client.get("/health", headers={"Origin": "https://evil.example"})) is None
    preflight = {"Origin": ORIGIN, "Access-Control-Request-Method": "POST"}
    assert allow(client.options("/v1/verify", headers=preflight)) == ORIGIN
    preflight["Origin"] = "https://evil.example"
    assert allow(client.options("/v1/verify", headers=preflight)) is None


def test_no_origin_is_allowed_unless_configured(monkeypatch):
    monkeypatch.delenv("FN_CORS", raising=False)
    client = TestClient(api.create_app())
    assert allow(client.get("/nope", headers={"Origin": ORIGIN})) is None


def test_origins_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("FN_CORS", "https://a.example.org/, http://localhost:5173")
    client = TestClient(api.create_app())
    for origin in ("https://a.example.org", "http://localhost:5173"):
        assert allow(client.get("/nope", headers={"Origin": origin})) == origin


@pytest.mark.parametrize("value", ["*", "https://*.example.org", "null", "example.org",
                                   "https://example.org/app", "https://a.example.org,*"])
def test_wildcards_and_inexact_origins_are_refused(monkeypatch, value):
    monkeypatch.setenv("FN_CORS", value)
    with pytest.raises(ValueError, match="FN_CORS"):
        api.create_app()


@pytest.mark.parametrize("code", ["internal_error", "payload_too_large", "rate_limited"])
def test_a_browser_can_read_errors(serve, monkeypatch, code):
    client = serve(hit(CLAIM))
    client.headers["Origin"] = ORIGIN
    r = ERRORS[code](client, monkeypatch)
    assert allow(r) == ORIGIN and "X-Request-ID" in r.headers["access-control-expose-headers"]


# ------------------------------------------------------------------ OpenAPI
def test_committed_openapi_document_is_current():
    committed = json.loads((ROOT / "docs" / "openapi.json").read_text(encoding="utf-8"))
    assert committed == openapi.document(), "run: python -m fakenews.service.openapi"


def test_openapi_is_valid():
    validator = pytest.importorskip("openapi_spec_validator")
    validator.validate(openapi.document())


def test_openapi_describes_our_errors_and_required_fields():
    document = openapi.document()
    assert "HTTPValidationError" not in json.dumps(document)
    for name in ("VerifyResponse", "FactCheckEvidence", "FactCheck", "ModelScores", "InputInfo",
                 "Meta", "Signals", "ErrorBody", "HealthResponse"):
        schema = document["components"]["schemas"][name]
        assert set(schema["required"]) == set(schema["properties"]), name
