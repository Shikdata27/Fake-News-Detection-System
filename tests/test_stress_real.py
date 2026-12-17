"""The constructed cases in research/stress_cases.tsv against the real models.

Needs the claim index and the NLI model, so it is skipped in CI. These are stress tests of known
failure modes, not a measure of real-world performance.
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "claim_index" / "meta.parquet").exists(),
                                reason="claim index not built")

spec = importlib.util.spec_from_file_location("stress_eval", ROOT / "research" / "09_stress_eval.py")
stress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stress)
CASES = stress.load_cases()


@pytest.fixture(scope="module")
def verifier():
    v = stress.Verifier()
    v.warmup()
    assert v.scorer.available, "the NLI model must load for these tests to mean anything"
    return v


# same wording, still no verdict: open limitations, listed by the start of the text
TOO_FAR = "the pasted claim scores just under the retrieval threshold against itself"
PADDING = "the reverse-direction veto reads a forwarding line as a contradiction"
KNOWN_MISSES = {"Germany now has just 20,000": TOO_FAR, "40 million Americans": TOO_FAR,
                "Forwarded as received. 5G": PADDING, "यह संदेश फ़ॉरवर्ड": PADDING}


def pick(*categories, lang=None, exclude_lang=None):
    params = []
    for i, c in enumerate(CASES):
        if c["category"] not in categories or lang not in (None, c["lang"]) or c["lang"] == exclude_lang:
            continue
        marks = [pytest.mark.xfail(reason=why, strict=True) for start, why in KNOWN_MISSES.items()
                 if c["category"] in ("verbatim", "forwarded") and c["text"].startswith(start)]
        params.append(pytest.param(c, id=f"{c['category']}-{c['lang']}-{i}", marks=marks))
    return params


@pytest.mark.parametrize("case", pick("denial", "rebuttal", "rebuttal_no_cue_word", "long_sentence",
                                  "swapped"))
def test_no_verdict(verifier, case):
    row = stress.run_case(verifier, case)
    assert not row["gave_verdict"], row["assessment"]


@pytest.mark.parametrize("case", pick("verbatim", "forwarded"))
def test_same_wording_gets_a_verdict(verifier, case):
    row = stress.run_case(verifier, case)
    assert row["gave_verdict"] and row["offered_right"], row["assessment"]


@pytest.mark.parametrize("case", pick("paraphrase", "question", exclude_lang="hinglish"))
def test_right_factcheck_is_shown_for_rewordings(verifier, case):
    row = stress.run_case(verifier, case)
    assert row["offered_right"], row["assessment"]


# ------------------------------------------------------------- known limitations, still open
@pytest.mark.xfail(reason="romanised Hindi is not matched", strict=False)
@pytest.mark.parametrize("case", pick("paraphrase", "question", lang="hinglish"))
def test_hinglish_rewordings_find_the_factcheck(verifier, case):
    assert stress.run_case(verifier, case)["offered_right"]


@pytest.mark.xfail(reason="C2: the model treats a different substance or animal as the same claim",
                   strict=True)
@pytest.mark.parametrize("text", [
    "Drinking cow urine cures coronavirus.",
    "गोमूत्र पीने से कोरोना ठीक हो जाता है।",
    "Eating fish spreads the coronavirus.",
])
def test_swapped_subject_is_not_even_offered(verifier, text):
    assert not [e for e in verifier.verify(text).evidence if e.stance in stress.OFFERED]
