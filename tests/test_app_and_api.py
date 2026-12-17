"""End-to-end tests of the Streamlit UI and FastAPI service.

They need the built claim index (models/claim_index) and are skipped otherwise, so the unit-test
suite still runs on a fresh clone / CI without the 80 MB artifacts.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "claim_index" / "meta.parquet").exists(),
                                reason="claim index not built (python -m fakenews.retrieval.index build)")

TAMIL_5G = "5G கோபுரங்கள் கொரோனா வைரஸை பரப்புகின்றன என்று சமூக வலைதளங்களில் தகவல் பரவி வருகிறது."
NEUTRAL = ("The Reserve Bank of India kept the repo rate unchanged at its latest monetary policy "
           "meeting, citing inflation and growth projections for the coming quarters.")


# ------------------------------------------------------------------ API
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from fakenews.service.api import app
    with TestClient(app) as c:   # runs lifespan -> loads index + model
        yield c


def test_health(client):
    j = client.get("/health").json()
    index = j["components"]["index"]
    assert j["status"] == "ok" and index["size"] > 50_000 and len(index["id"]) == 16


def test_cross_lingual_match_tamil_to_english_factcheck(client):
    r = client.post("/v1/verify", json={"text": TAMIL_5G}).json()
    assert r["input"]["language"] == "ta"
    # found across languages, but identity cannot be established, so no verdict
    assert r["verdict"] == "none" and r["reason"] == "possible_match"
    top = r["evidence"][0]
    assert top["match"] == "possibly_related" and top["model_scores"]["similarity"] >= 0.90
    assert top["fact_check"]["rating_class"] == "false"
    assert r["meta"]["nli_revision"] and r["meta"]["classifier_id"] and len(r["meta"]["index_id"]) == 16


def test_no_match_never_claims_true(client):
    r = client.post("/v1/verify", json={"text": NEUTRAL}).json()
    assert (r["verdict"], r["reason"]) == ("none", "no_candidates")
    assert "does not mean the content is true" in r["message"].lower()


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/x", "http://169.254.169.254/latest",
                                 "http://localhost/admin", "http://10.0.0.5/"])
def test_private_urls_are_rejected(client, url):
    assert client.post("/v1/verify", json={"url": url}).status_code == 422


def test_requires_input(client):
    assert client.post("/v1/verify", json={}).status_code == 422
    assert client.post("/v1/verify", json={"text": "   "}).status_code == 422


# ------------------------------------------------------------------ UI
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()


def test_ui_loads_without_exception():
    at = _app()
    assert not at.exception
    assert at.title[0].value == "Fact-check assistant"


def test_ui_example_then_check_shows_possible_match():
    at = _app()
    at.button(key="btn_ex_ta").click().run()
    assert at.text_area(key="text_in").value.startswith("5G")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert not at.error, "a cross-language match must not be shown as a verdict"
    assert any("could not be established" in i.value for i in at.info)


@pytest.mark.parametrize("text,alert", [
    ("5G technology is spreading coronavirus", "error"),
    ("5G technology is spreading coronavirus. This is false.", "info"),
])
def test_ui_verdict_only_for_matching_wording_without_denial(text, alert):
    at = _app()
    at.text_area(key="text_in").set_value(text)
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert bool(at.error) == (alert == "error")


def test_ui_hindi_denial_message():
    at = _app()
    at.segmented_control(key="ui_pick").set_value("hi").run()
    at.text_area(key="text_in").set_value("चिकन खाने से होता है कोरोना वायरस। यह झूठ है।")
    at.form_submit_button[0].click().run()
    assert not at.exception and not at.error
    assert any("कोई निर्णय लागू नहीं" in i.value for i in at.info)


def test_ui_hindi_interface():
    at = _app()
    at.segmented_control(key="ui_pick").set_value("hi").run()
    assert not at.exception
    assert at.title[0].value == "तथ्य-जाँच सहायक"


def test_ui_empty_submit_warns():
    at = _app()
    at.form_submit_button[0].click().run()
    assert at.warning and not at.exception


# ------------------------------------------------------------------ real models: regressions
@pytest.mark.parametrize("text", [
    "Doctors confirm that drinking hot water does not kill the coronavirus.",
    "Washing hands with soap helps prevent the spread of coronavirus.",
    "Vaccines do not cause autism, large studies have found.",
    "गर्म पानी पीने से कोरोना वायरस नहीं मरता है।",
    "qwzx plmk vbnt zzrt hjkl asdf lorem blorp.",
])
def test_previously_false_debunks_stay_fixed(client, text):
    r = client.post("/v1/verify", json={"text": text}).json()
    assert r["verdict"] != "rated_false"


@pytest.mark.parametrize("text", [
    "Drinking hot water every 15 minutes kills the coronavirus.",
    "गर्म पानी पीने से कोरोना वायरस मर जाता है।",
])
def test_false_claims_are_still_surfaced(client, text):
    r = client.post("/v1/verify", json={"text": text}).json()
    assert r["reason"] == "possible_match"
    assert r["evidence"][0]["match"] == "possibly_related"
    assert r["evidence"][0]["fact_check"]["rating_class"] == "false"


def test_a_pasted_claim_gets_the_new_verdict_wording(client):
    r = client.post("/v1/verify", json={"text": "5G technology is spreading coronavirus"}).json()
    assert (r["verdict"], r["reason"]) == ("rated_false", "same_wording")
    assert r["message"].startswith("A fact-check of this claim rated it false")
