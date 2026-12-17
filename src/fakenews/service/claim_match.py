"""Two deterministic checks that do not depend on the NLI model.

The model judges whether two texts agree, but it cannot establish that they are the *same* claim:
it scored "cow urine cures coronavirus" as entailing a claim about alcohol at 0.999, and it
accepted many "it is not true that ..." sentences as agreement. So:

* identity  - a verdict is only asserted when the user's wording matches the checked claim;
* denial    - words that dispute a claim (English, Hindi, romanised Hindi) block the verdict.

Both can only withhold a verdict, never create one for a different claim.
"""
from __future__ import annotations

import re
import unicodedata

from fakenews.text import normalize

_LABEL = re.compile(r"^\s*(claim|दावा)\s*[:\-–—]\s*", re.I)


def wording(text: str) -> str:
    """The words of `text`, ignoring case, punctuation, emoji and a leading "Claim:" label."""
    text = _LABEL.sub("", normalize(text)).casefold()
    # keep letters, combining marks (Indic vowel signs), digits, currency and %
    kept = (c if unicodedata.category(c)[0] in "LMN" or unicodedata.category(c) == "Sc" or c == "%"
            else " " for c in text)
    return " ".join("".join(kept).split())


def identical_part(parts: list[str], claim: str) -> str | None:
    """The sentence (or whole text) in `parts` with the same words as `claim`, if there is one."""
    target = wording(claim)
    if len(target.split()) < 2:
        return None
    return next((p for p in parts if wording(p) == target), None)


def _fold(text: str) -> str:
    """Lower-case and drop the Devanagari nukta, so फ़र्ज़ी and फर्जी read the same."""
    return unicodedata.normalize("NFD", normalize(text)).replace("\u093c", "").casefold()


_DENIAL = re.compile("|".join([
    # English
    r"\b(?:not true|isn'?t true|untrue|false|falsely|fake|hoax|rumou?rs?|misinformation"
    r"|disinformation|misleading|fabricated|baseless|debunk\w*|myth"
    r"|no (?:truth|evidence|proof|basis)|(?:do not|don'?t) believe)\b",
    # Hindi (matched after the nukta is removed)
    r"सच नहीं|सच्चाई नहीं|सही नहीं|झूठ|गलत|अफवाह|फर्जी|फेक|भ्रामक|निराधार|बेबुनियाद|खंडन|मनगढंत"
    r"|कोई आधार नहीं|कोई सबूत नहीं|कोई प्रमाण नहीं|(?:विश्वास|यकीन|भरोसा) (?:न|ना|मत) ",
    # romanised Hindi
    r"\b(?:sach(?:chai)? nahi+n?|sahi nahi+n?|jhoo?th\w*|jhut|galat|afwa+h|farzi|fargi"
    r"|bhramak|niradhar|koi saboot nahi+n?)\b",
]))


def disputes(sentences: list[str], claim: str) -> bool:
    """True if the user's text uses denial words that the claim itself does not contain."""
    target = wording(claim)
    in_claim = set(_DENIAL.findall(_fold(claim)))
    return any(set(_DENIAL.findall(_fold(s))) - in_claim
               for s in sentences if wording(s) != target)
