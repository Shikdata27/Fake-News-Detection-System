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

    for source in trusted_sources:
        if source in url:
            return trusted_sources[source]

    return 40