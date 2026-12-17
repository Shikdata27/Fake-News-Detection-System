"""Regression tests for the Phase 1.5 review. Stand-in index and model, so they run in CI.

The stand-in model deliberately says "entails" where the real one was seen to be wrong: the rules
under test must hold however confident the model is.
"""
import re
import sys
import types

import pytest
from fastapi.testclient import TestClient

from fakenews.service import api, stance
from fakenews.service.pipeline import claim_queries, split_claims
from fakes import FakeScorer, hit, verifier

EN = "Drinking hot water cures the coronavirus"
HI = "गर्म पानी पीने से कोरोना वायरस मर जाता है"
ALCOHOL = "शराब से ठीक होता है कोरोना वायरस"
VERDICTS = {"matches_debunked_claim", "matches_verified_true_claim", "mixed_evidence"}


class Agrees(FakeScorer):
    """Says every text entails every claim, the worst case for a wrong or negated match."""

    def score(self, pairs):
        return [(0.99, 0.0) for _ in pairs]


class Raises(FakeScorer):
    def score(self, pairs):
        raise RuntimeError("out of memory")


def check(text, claim=EN, scorer=None, verdict="false"):
    return verifier([hit(claim, verdict)], scorer or Agrees()).verify(text)


# ------------------------------------------------------------- identity: when a verdict is allowed
@pytest.mark.parametrize("text,claim", [(EN + ".", EN), (HI + "।", HI), (EN + "?", EN),
                                        ("Forwarded as received.\n" + EN + "\nPlease share", EN)])
def test_same_wording_gets_the_verdict(text, claim):
    res = check(text, claim)
    assert res.assessment == "matches_debunked_claim"
    assert res.evidence[0].stance == "same"
    assert res.summary.startswith("A fact-check of this claim rated it false")


@pytest.mark.parametrize("text,claim", [
    ("गोमूत्र पीने से कोरोना ठीक हो जाता है।", ALCOHOL),          # different substance
    ("Eating fish spreads the coronavirus.", "Eating chicken spreads the coronavirus"),
    ("Drinking alcohol protects you from dengue.", "Drinking alcohol protects you from malaria"),
    ("Hot water gets rid of the virus, people say.", EN),           # paraphrase
    ("Is it true that " + EN.lower() + "?", EN),                    # question about it
    ("sharab peene se corona virus theek ho jata hai", ALCOHOL),    # romanised Hindi
])
def test_model_agreement_alone_is_only_a_possible_match(text, claim):
    res = check(text, claim)
    assert res.assessment == "inconclusive" and res.reason == "possible_match"
    assert res.evidence[0].stance == "possible"
    assert "possibly related" in res.summary.lower()


def test_true_rated_claims_follow_the_same_rule():
    assert check(EN, verdict="true").assessment == "matches_verified_true_claim"
    assert check("People say hot water gets rid of the virus.", verdict="true").assessment == "inconclusive"


# ------------------------------------------------------------- denials and rebuttals
@pytest.mark.parametrize("text,claim", [
    ("It is not true that drinking hot water cures the coronavirus.", EN),
    ("The claim that hot water cures it is a hoax.", EN),
    ("यह बात सच नहीं है कि " + HI + "।", HI),
    ("yeh sach nahi hai ki garam paani se corona virus mar jata hai", HI),
    (EN + ". This is false.", EN),
    (EN + ". Fake.", EN),
    ("Do not believe this rumour. " + EN + ".", EN),
    (HI + "। यह झूठ है।", HI),
    (HI + "।यह दावा फ़र्ज़ी है।", HI),
    (HI + "। यह बिल्कुल अफवाह है।", HI),
    (HI + ". yeh bilkul jhooth hai.", HI),
])
def test_denials_and_rebuttals_get_no_verdict(text, claim):
    res = check(text, claim)
    assert res.assessment == "inconclusive" and res.reason == "denial_detected"


def test_a_contradiction_elsewhere_withholds_the_verdict_without_claiming_a_denial():
    scorer = FakeScorer((EN, EN, 0.99, 0.0), ("Scientists disagree", EN, 0.0, 0.9))
    res = check(EN + ". Scientists disagree entirely.", scorer=scorer)
    assert res.assessment == "inconclusive" and res.reason == "conflicting_text"


def test_a_denial_word_that_belongs_to_the_claim_does_not_block_it():
    claim = "Fake 2000 rupee notes are being printed in the city"
    assert check(claim + ".", claim).assessment == "matches_debunked_claim"


def test_plain_contradiction_is_reported_as_such():
    res = check("Hot water never cures it.", scorer=FakeScorer(("Hot water never", EN, 0.0, 0.99)))
    assert res.assessment == "inconclusive" and res.reason == "says_opposite"


@pytest.mark.parametrize("scorer,verdict,reason", [
    (None, "mixed", "rating_unclear"),
    (FakeScorer(), "false", "not_confirmed"),
    (FakeScorer(available=False), "false", "validator_unavailable"),
])
def test_each_inconclusive_case_has_its_own_reason(scorer, verdict, reason):
    res = check(EN, scorer=scorer or Agrees(), verdict=verdict)
    if reason == "not_confirmed":
        res = check("Something else about water.", scorer=scorer)
    assert res.assessment == "inconclusive" and res.reason == reason


# ------------------------------------------------------------- splitting
def test_short_sentences_are_kept():
    text = "5G spreads corona. " + "The towers were installed across the city last month by a company."
    assert "5G spreads corona." in split_claims(text)
    assert "यह झूठ है।" in split_claims("चिकन खाने से होता है कोरोना वायरस।यह झूठ है।")


@pytest.mark.parametrize("filler,ending", [
    ("people keep forwarding it to each other and ", "it is completely false"),
    ("लोग इसे एक दूसरे को लगातार भेज रहे हैं और ", "यह पूरी तरह झूठ है"),
])
def test_long_sentences_keep_their_ending(filler, ending):
    text = EN + " they say, " + filler * 12 + ending
    assert len(text) > 500
    parts = split_claims(text)
    assert any(p.endswith(ending) for p in parts) and all(len(p) <= 400 for p in parts)
    assert check(text).assessment not in VERDICTS


def test_hindi_clause_splitting_does_not_cut_words():
    text = ("सोशल मीडिया पर किसानों को लेकर एक संदेश वायरल हो रहा है कि सरकार ने किसान सम्मान निधि की राशि "
            "बढ़ाकर बारह हजार रुपये सालाना कर दी है और यह पैसा अगले महीने से खातों में आएगा")
    words = set(re.split(r"\s+", text))
    for query in claim_queries([text]):
        assert set(query.split()) <= words, f"a word was cut: {query}"
    assert any(q.startswith("सरकार") for q in claim_queries([text])), "कि as a word still splits"


# ------------------------------------------------------------- style warning
class Elevated:
    class word:
        vocabulary_ = {w: i for i, w in enumerate("the government said today that new".split())}

        @staticmethod
        def build_analyzer():
            return str.split

    def predict_proba_fake(self, texts):
        return [0.9]

    def explain(self, text, top=6):
        return {"toward_fake": [], "toward_credible": []}


def test_style_warning_is_shown_on_inconclusive_results():
    v = verifier([hit(EN)], FakeScorer())
    v.model = Elevated()
    res = v.verify("the government said today that the new the government said today " * 5)
    assert res.assessment == "inconclusive" and "style_elevated" in res.caveat_codes


# ------------------------------------------------------------- model failures
def _client(monkeypatch, scorer):
    monkeypatch.setitem(api._state, "verifier", verifier([hit(EN)], scorer))
    monkeypatch.setattr(api, "_hits", {})
    return TestClient(api.app, raise_server_exceptions=False)


def test_scoring_error_gives_no_verdict_instead_of_a_server_error(monkeypatch):
    r = _client(monkeypatch, Raises()).post("/v1/verify", json={"text": EN})
    assert r.status_code == 200
    assert r.json()["verdict"] == "none" and r.json()["reason"] == "validator_unavailable"
    assert "validator_unavailable" in [w["code"] for w in r.json()["warnings"]]


def test_health_is_degraded_without_the_validation_model(monkeypatch):
    j = _client(monkeypatch, FakeScorer(available=False)).get("/health").json()
    assert j["status"] == "degraded" and j["components"]["validator"]["ready"] is False


class Weights:
    """Stands in for the loaded transformers objects."""

    def __init__(self, fail):
        self.fail = fail

    def __call__(self, *args, **kwargs):
        if self.fail:
            raise RuntimeError("scoring failed")
        raise AssertionError("not used")


def test_health_is_degraded_after_a_scoring_error(monkeypatch):
    # score() imports torch before it reaches the failing tokenizer; CI does not install torch
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    scorer = stance.NliScorer("unused", None)
    scorer._tok, scorer._model = Weights(fail=True), object()
    client = _client(monkeypatch, scorer)
    assert client.get("/health").json()["status"] == "ok"
    client.post("/v1/verify", json={"text": EN})
    j = client.get("/health").json()
    assert j["status"] == "degraded" and j["components"]["validator"]["ready"] is False


def test_model_loading_is_retried_after_a_failure(monkeypatch):
    transformers = pytest.importorskip("transformers")
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(1)
        raise OSError("no network")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fail)
    scorer = stance.NliScorer("unused", None)
    assert not scorer.available and not scorer.available
    assert len(attempts) == 1, "no reload on every request"
    monkeypatch.setattr(stance, "RETRY_SECONDS", 0, raising=False)
    assert not scorer.available and len(attempts) == 2
