from urllib.parse import urlparse

trusted_sources = {
    "bbc.com": 95,
    "reuters.com": 96,
    "apnews.com": 94,
    "ndtv.com": 90,
    "thehindu.com": 92,
    "indiatoday.in": 88,
    "cnn.com": 93,
    "nytimes.com": 95,
    "theguardian.com": 94,
    "bloomberg.com": 96
}

def get_source_score(url):

    # compare the host name, not any substring: "bbc.com.evil.site" is not the BBC
    host = (urlparse(url if "//" in url else "//" + url).hostname or "").lower().rstrip(".")

    for source, score in trusted_sources.items():
        if host == source or host.endswith("." + source):
            return score

    return 40