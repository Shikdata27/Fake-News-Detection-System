import numpy as np
import pandas as pd
import pytest

from fakenews.data.loaders import normalise_rating
from fakenews.eval.metrics import evaluate, expected_calibration_error
from fakenews.eval.splits import cap, group_split, random_split
from fakenews.text import detect_lang, dominant_script, normalize, scrub_source_cues, text_hash


# ---------------------------------------------------------------- text
def test_normalize_collapses_whitespace_and_zero_width():
    assert normalize("  a​  b \n c ") == "a b c"
    assert normalize(None) == ""


def test_text_hash_ignores_case_and_spacing():
    assert text_hash("Hello   World") == text_hash(" hello world ")
    assert text_hash("a") != text_hash("b")


@pytest.mark.parametrize("text,script", [
    ("यह एक समाचार है", "devanagari"), ("এটি একটি খবর", "bengali"),
    ("இது ஒரு செய்தி", "tamil"), ("This is news", "latin"), ("یہ ایک خبر ہے", "arabic"),
])
def test_dominant_script(text, script):
    assert dominant_script(text) == script


@pytest.mark.parametrize("text,lang", [
    ("এটি একটি খবর যা সত্য নয়", "bn"), ("இது ஒரு செய்தி", "ta"),
    ("ఇది ఒక వార్త", "te"), ("ഇത് ഒരു വാർത്തയാണ്", "ml"),
])
def test_single_script_languages_are_exact(text, lang):
    assert detect_lang(text) == lang


def test_scrub_removes_publisher_fingerprints():
    t = "WASHINGTON (Reuters) - The senate voted. See https://x.co/a @user pic.twitter.com/abc"
    s = scrub_source_cues(t)
    assert "Reuters" not in s and "http" not in s and "@user" not in s and "twitter" not in s
    assert "senate voted" in s


# ---------------------------------------------------------------- rating normalisation
@pytest.mark.parametrize("raw,expected", [
    ("False", "false"), ("FALSE", "false"), ("Pants on Fire", "false"), ("Misleading", "false"),
    ("भ्रामक", "false"), ("பொய்", "false"), ("ತಪ್ಪು", "false"), ("نادرست", "false"),
    ("True", "true"), ("Mostly True", "true"), ("सच", "true"), ("صحيح", "true"),
    ("Half True", "mixed"), ("Partly False", "mixed"), ("Missing Context", "mixed"),
    ("", "unknown"), (None, "unknown"), ("Explainer", "unknown"),
])
def test_normalise_rating(raw, expected):
    assert normalise_rating(raw) == expected


# ---------------------------------------------------------------- splits & metrics
@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 600
    return pd.DataFrame({
        "text": [f"doc {i}" for i in range(n)],
        "y_fake": rng.integers(0, 2, n),
        "group": [f"site{i % 20}" for i in range(n)],
    })


def test_random_split_is_stratified(frame):
    tr, te = random_split(frame)
    assert abs(tr.y_fake.mean() - te.y_fake.mean()) < 0.05
    assert not set(tr.index) & set(te.index)


def test_group_split_never_shares_groups(frame):
    tr, te = group_split(frame)
    assert not set(tr.group) & set(te.group)
    assert tr.y_fake.nunique() == 2 and te.y_fake.nunique() == 2


def test_cap_preserves_class_ratio(frame):
    c = cap(frame, 200)
    assert len(c) <= 205 and abs(c.y_fake.mean() - frame.y_fake.mean()) < 0.05


def test_metrics_perfect_and_calibration():
    y = np.array([0, 0, 1, 1])
    m = evaluate(y, np.array([0.0, 0.1, 0.9, 1.0]))
    assert m["acc"] == 1.0 and m["auroc"] == 1.0
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    # confidently wrong => large ECE
    assert expected_calibration_error(y, np.array([1.0, 1.0, 0.0, 0.0])) == 1.0


def test_auroc_is_nan_with_one_class():
    assert np.isnan(evaluate(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9]))["auroc"])
