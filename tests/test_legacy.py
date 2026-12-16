"""The deprecated v1 app must not overstate what it knows."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _source_checker():
    spec = importlib.util.spec_from_file_location("sc", ROOT / "utils" / "source_checker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("url,score", [
    ("https://www.bbc.com/news", 95), ("https://edition.cnn.com/x", 93),
    ("https://bbc.com.evil.site/news", 40), ("https://notbbc.com/", 40),
    ("https://evil.site/?ref=reuters.com", 40),
])
def test_source_score_matches_hosts_not_substrings(url, score):
    assert _source_checker().get_source_score(url) == score


def _analyse(text):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "fake_news_web_app.py"), default_timeout=120).run()
    at.text_area[0].input(text)
    at.button(key="analyze_text").click().run()
    at.button(key="analyze_button").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


needs_models = pytest.mark.skipif(
    not (ROOT / "advanced_fake_news_model.pkl").exists() or not importlib.util.find_spec("PyPDF2"),
    reason="legacy pickles or the `legacy` extra not available")


@needs_models
@pytest.mark.parametrize("text", [
    "qwzx plmk vbnt zzrt", "सरकार ने आज नई शिक्षा नीति की घोषणा की।",
    "The central bank kept its benchmark interest rate unchanged on Friday.",
])
def test_legacy_app_says_inconclusive_for_unsupported_input(text):
    at = _analyse(text)
    assert any(w.value.startswith("Inconclusive") for w in at.warning)
    shown = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "Confidence:" not in shown and "NEWS DETECTED" not in shown


@needs_models
def test_legacy_app_shows_no_accuracy_claim():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "fake_news_web_app.py"), default_timeout=120).run()
    assert [m.label for m in at.metric] == ["Model", "Vectorizer"]
