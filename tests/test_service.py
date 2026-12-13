import pytest

from fakenews.service.pipeline import split_claims
from fakenews.service.source import host_of, is_public_host, score_source


@pytest.mark.parametrize("url,label", [
    ("https://www.bbc.com/news/x", "trusted"),
    ("https://news.bbc.co.uk/a", "trusted"),
    ("https://www.thehindu.com/x", "trusted"),
    ("https://www.boomlive.in/fact-check/x", "fact_checker"),
    ("https://bbc.com.evil.site/news", "unknown"),    # old substring check trusted this
    ("https://notbbc.com/story", "unknown"),
    ("https://example.org/a", "unknown"),
    ("", "invalid"),
])
def test_source_matches_hosts_not_substrings(url, label):
    assert score_source(url).label == label


def test_host_of_handles_missing_scheme_and_www():
    assert host_of("www.Reuters.com/world") == "reuters.com"
    assert host_of("https://a.b.c:8080/x") == "a.b.c"


@pytest.mark.parametrize("host,ok", [
    ("127.0.0.1", False), ("10.1.2.3", False), ("192.168.0.5", False), ("169.254.169.254", False),
    ("::1", False), ("localhost", False), ("db.internal", False), ("intranet", False),
    ("8.8.8.8", True), ("example.com", True), ("news.bbc.co.uk", True),
])
def test_ssrf_guard(host, ok):
    assert is_public_host(host) is ok


def test_split_claims_handles_devanagari_sentences_and_title():
    text = ("प्रधानमंत्री ने घोषणा की कि कल से सभी बैंक खाते बंद हो जाएंगे। यह खबर सोशल मीडिया पर "
            "तेजी से वायरल हो रही है। छोटा वाक्य। सरकार ने इस दावे का खंडन नहीं किया है अभी तक।")
    out = split_claims(text, title="सभी बैंक खाते कल बंद होंगे, वायरल दावा")
    assert out[0].startswith("सभी बैंक")           # title first
    assert all(len(s) >= 15 for s in out)
    assert "छोटा वाक्य।" not in out                  # too short to be a claim


def test_split_claims_never_empty():
    assert split_claims("short") == ["short"]
