"""The same PDF must give the same result in the API and in both Streamlit apps.

A stand-in verifier, so this needs no models. Streamlit's test runner cannot upload files, so the
upload widget is replaced by one that returns the test's bytes.
"""
import os
from io import BytesIO
from pathlib import Path

import pytest
import streamlit
from fastapi.testclient import TestClient
from pypdf import PdfReader, PdfWriter
from streamlit.testing.v1 import AppTest

from fakenews.service import api, contract, pipeline
from fakenews.service.pdf import extract_pdf
from fakes import hit, verifier
from test_contract import Agrees, make_pdf

ROOT = Path(__file__).resolve().parents[1]
CLAIM = "Drinking hot water every fifteen minutes cures the coronavirus"
WRAPPED = make_pdf("A message has been doing the rounds this week.\nDrinking hot water every fifteen\n"
                   "minutes cures the coronavirus.\nPeople are sharing it widely.")


def rewrite(data, *, user_password=None, attachment=None):
    writer = PdfWriter(clone_from=PdfReader(BytesIO(data)))
    if attachment:
        writer.add_attachment("padding.bin", attachment)
    if user_password is not None:
        writer.encrypt(user_password=user_password, owner_password="owner", algorithm="RC4-128")
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


class Upload:
    def __init__(self, data):
        self.data, self.file_id = data, str(id(data))

    def getvalue(self):
        return self.data


@pytest.fixture
def seen(monkeypatch):
    """One stand-in verifier for the API and Streamlit; records the text each of them checks."""
    v = verifier([hit(CLAIM)], Agrees())
    texts = []
    real = v.verify
    v.verify = lambda text, **kwargs: (texts.append(text), real(text, **kwargs))[1]
    monkeypatch.setattr(pipeline, "Verifier", lambda: v)
    monkeypatch.setattr(api, "_state", {"verifier": v})
    monkeypatch.setattr(api, "_hits", {})
    streamlit.cache_resource.clear()
    streamlit.cache_data.clear()
    yield texts
    streamlit.cache_resource.clear()
    streamlit.cache_data.clear()


def through_api(data):
    client = TestClient(api.create_app([]))
    return client.post("/v1/verify/pdf", files={"file": ("a.pdf", data, "application/pdf")}).json()


def through_streamlit(monkeypatch, data):
    monkeypatch.setattr(streamlit, "file_uploader", lambda *a, **k: Upload(data))
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    at.segmented_control(key="mode").set_value("pdf").run()
    at.form_submit_button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("data", [
    WRAPPED,                                                   # a sentence wrapped over two lines
    make_pdf("The city council met on Tuesday to discuss the new water supply budget."),
    make_pdf(*[f"This is page number {i} of a long report about water supply." for i in range(31)]),
    rewrite(WRAPPED, user_password=""),                        # restricted, but opens without one
], ids=["wrapped", "unrelated", "31-pages", "restricted"])
def test_api_and_streamlit_check_the_same_text_and_agree(seen, monkeypatch, data):
    response = through_api(data)
    at = through_streamlit(monkeypatch, data)
    result = at.session_state["result"]
    assert len(seen) == 2 and seen[0] == seen[1]
    assert response["verdict"] == contract._VERDICTS[result["assessment"]].value
    assert [e["fact_check"]["claim"] for e in response["evidence"]] == [e["claim"] for e in result["evidence"]]


def test_a_wrapped_claim_gets_the_verdict_in_both(seen, monkeypatch):
    assert through_api(WRAPPED)["verdict"] == "rated_false"
    assert through_streamlit(monkeypatch, WRAPPED).error, "expected the 'rated false' alert"


@pytest.mark.parametrize("data,code", [
    (rewrite(WRAPPED, user_password="secret"), "pdf_unreadable"),
    (make_pdf(""), "pdf_no_text"),
    (b"not a pdf at all", "unsupported_file_type"),
    (b"%PDF-1.4\nbroken", "pdf_unreadable"),
], ids=["password", "no-text", "not-a-pdf", "broken"])
def test_both_refuse_what_cannot_be_read(seen, monkeypatch, data, code):
    assert through_api(data)["error"]["code"] == code
    at = through_streamlit(monkeypatch, data)
    assert at.error and at.session_state["result"] is None and not seen


def test_only_the_api_caps_the_file_size(seen, monkeypatch):
    big = rewrite(WRAPPED, attachment=os.urandom(5_100_000))
    assert through_api(big)["error"]["code"] == "payload_too_large"
    assert through_streamlit(monkeypatch, big).session_state["result"] is not None


def test_no_cap_means_the_whole_document():
    data = make_pdf(*[f"Page {i} of a very long report about the water supply." for i in range(40)])
    text, truncated = extract_pdf(data, max_bytes=None, max_pages=None, max_chars=None, min_chars=1)
    assert "Page 39 " in text and not truncated


@pytest.mark.skipif(not (ROOT / "advanced_fake_news_model.pkl").exists(), reason="legacy pickles not available")
def test_legacy_app_uses_the_same_reader(monkeypatch):
    monkeypatch.setattr(streamlit, "file_uploader", lambda *a, **k: Upload(WRAPPED))
    at = AppTest.from_file(str(ROOT / "fake_news_web_app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["news_text"] == extract_pdf(WRAPPED)[0]


@pytest.mark.skipif(not (ROOT / "advanced_fake_news_model.pkl").exists(), reason="legacy pickles not available")
def test_legacy_app_reports_an_unreadable_pdf(monkeypatch):
    monkeypatch.setattr(streamlit, "file_uploader", lambda *a, **k: Upload(b"%PDF-1.4\nbroken"))
    at = AppTest.from_file(str(ROOT / "fake_news_web_app.py"), default_timeout=120).run()
    assert not at.exception and at.error and at.session_state["news_text"] == ""
