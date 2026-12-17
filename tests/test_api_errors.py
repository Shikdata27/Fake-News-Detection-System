"""API error responses. Uses a stub verifier, so it runs without the claim index."""
import pytest
from fastapi.testclient import TestClient

from fakenews.service import api
from fakes import FakeScorer, hit, verifier


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(api._state, "verifier", verifier([hit("A claim")], FakeScorer()))
    monkeypatch.setattr(api, "_hits", {})
    return TestClient(api.app)   # no `with`: the lifespan would load the real models


def test_health_reports_validator(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["components"]["validator"]["ready"] is True


@pytest.mark.parametrize("body", [
    {}, {"text": "   "}, {"text": "x" * 20_001}, {"url": "x" * 2049}, {"text": 5}, {"url": ["a"]},
])
def test_bad_requests_get_422(client, body):
    r = client.post("/v1/verify", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["code"] in ("invalid_request", "input_too_long")


def test_malformed_json_gets_422(client):
    r = client.post("/v1/verify", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://localhost/x", "ftp://example.com/", "http://example.com:22/",
    "not a url", "http://user:pw@example.com/",
])
def test_refused_urls_get_422_with_a_reason(client, url):
    r = client.post("/v1/verify", json={"url": url})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "url_not_allowed" and r.json()["error"]["message"]


def test_wrong_method_and_path(client):
    assert client.get("/v1/verify").status_code == 405
    assert client.get("/nope").status_code == 404


def test_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setattr(api, "RATE_PER_MIN", 2)
    codes = [client.post("/v1/verify", json={"text": "hello there"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_response_carries_stance_and_no_unconfirmed_verdict(client):
    j = client.post("/v1/verify", json={"text": "Some statement about a claim."}).json()
    assert (j["verdict"], j["reason"]) == ("none", "not_confirmed")
    assert j["evidence"][0]["match"] == "related_topic"
