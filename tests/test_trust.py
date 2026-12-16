"""A verdict needs agreement, not just similarity. No index or model downloads needed."""
import pytest

from fakes import FakeScorer, hit, verifier

CLAIM = "Drinking hot water cures the coronavirus"
USER = "Drinking hot water cures the coronavirus."
HINDI = "गर्म पानी पीने से कोरोना वायरस मर जाता है।"


def test_similarity_alone_never_debunks():
    res = verifier([hit(CLAIM, score=0.99)], FakeScorer()).verify("Hot water and the coronavirus, a note.")
    assert res.assessment == "inconclusive"
    assert [e.stance for e in res.evidence] == ["related"]
    assert "does not mean" in res.summary.lower()


@pytest.mark.parametrize("text,assessment,stance", [
    (USER, "matches_debunked_claim", "same"),
    (HINDI, "inconclusive", "possible"),   # another language: the model agrees, wording cannot
])
def test_agreement_in_english_and_hindi(text, assessment, stance):
    res = verifier([hit(CLAIM)], FakeScorer((text[:10], CLAIM, 0.97, 0.01))).verify(text)
    assert res.assessment == assessment
    assert res.evidence[0].stance == stance and res.evidence[0].entailment == 0.97
    assert "similarity" not in res.summary.lower()    # similarity is not a confidence


@pytest.mark.parametrize("text", [
    "Drinking hot water does not cure the coronavirus.",
    "गर्म पानी पीने से कोरोना वायरस नहीं मरता है।",
])
def test_negated_statement_is_not_debunked(text):
    res = verifier([hit(CLAIM)], FakeScorer((text[:12], CLAIM, 0.01, 0.98))).verify(text)
    assert res.assessment == "inconclusive"
    assert res.evidence[0].stance == "opposite"


def test_full_sentence_vetoes_a_negation_stripped_clause():
    text = ("It is completely untrue, whatever people keep forwarding to each other, that drinking "
            "hot water every fifteen minutes cures the coronavirus")
    scorer = FakeScorer(("It is completely untrue", CLAIM, 0.02, 0.97),
                        ("drinking hot water", CLAIM, 0.95, 0.01))
    res = verifier([hit(CLAIM)], scorer).verify(text)
    assert any(premise.startswith("drinking hot water") for premise, _ in scorer.calls), \
        "the clause without the negation must have been tried for this test to mean anything"
    assert res.assessment != "matches_debunked_claim"


def test_contradiction_in_the_reverse_direction_also_vetoes():
    # entailed one way, contradicted the other: do not assert anything
    scorer = FakeScorer((USER, CLAIM, 0.9, 0.0), (CLAIM, USER, 0.0, 0.9))
    res = verifier([hit(CLAIM)], scorer).verify(USER)
    assert res.assessment == "inconclusive" and res.evidence[0].stance == "unclear"


def test_fails_closed_without_validation_model():
    res = verifier([hit(CLAIM, score=0.99)], FakeScorer(available=False)).verify(USER)
    assert res.assessment == "inconclusive"
    assert res.evidence[0].stance == "unverified"
    assert "validator_unavailable" in res.caveat_codes


def test_true_rated_and_disagreeing_and_partial_ratings():
    agree = (USER[:10], CLAIM, 0.95, 0.01)
    other = CLAIM + "!"      # a second fact-check of the same wording
    agree2 = (USER[:10], other, 0.95, 0.01)

    res = verifier([hit(CLAIM, "true")], FakeScorer(agree)).verify(USER)
    assert res.assessment == "matches_verified_true_claim"
    res = verifier([hit(CLAIM), hit(other, "true")], FakeScorer(agree, agree2)).verify(USER)
    assert res.assessment == "mixed_evidence"
    res = verifier([hit(CLAIM, "mixed")], FakeScorer(agree)).verify(USER)
    assert res.assessment == "inconclusive"


def test_low_similarity_is_not_even_a_candidate():
    res = verifier([hit(CLAIM, score=0.80)], FakeScorer((USER, CLAIM, 0.99, 0.0))).verify(USER)
    assert res.assessment == "no_fact_check_found" and res.evidence == []


# ------------------------------------------------------------------ style classifier gating
class StubModel:
    class word:
        vocabulary_ = {w: i for i, w in enumerate("the government said today that new".split())}

        @staticmethod
        def build_analyzer():
            return str.split

    def predict_proba_fake(self, texts):
        return [0.9]

    def explain(self, text, top=6):
        return {"toward_fake": [], "toward_credible": []}


@pytest.mark.parametrize("text,reason", [
    ("short", "text_too_short"),
    ("Le gouvernement a déclaré aujourd'hui que la nouvelle mesure sera appliquée. " * 4,
     "style_unsupported_language"),
    ("the government said today " + "zzqx brrt wuggle snorf plinth quaz " * 12,
     "style_unrecognised_text"),
])
def test_unsupported_text_gets_no_style_score(text, reason, monkeypatch):
    v = verifier([], FakeScorer())
    v.model = StubModel()
    if reason == "style_unrecognised_text":
        monkeypatch.setattr("fakenews.service.pipeline.detect_lang", lambda t: "en")
    res = v.verify(text)
    assert res.classifier is None and reason in res.caveat_codes


def test_supported_text_gets_a_labelled_style_score():
    v = verifier([], FakeScorer())
    v.model = StubModel()
    res = v.verify("the government said today that the new the government said today " * 5)
    assert res.classifier["band"] == "elevated"
    assert "not the probability" in res.classifier["note"].lower()
