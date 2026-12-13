"""Language-agnostic text utilities: normalisation, script detection, source-cue scrubbing."""
from __future__ import annotations

import hashlib
import re
import unicodedata

_ZW = re.compile("[​‌‍⁠﻿]")
_WS = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_HANDLE = re.compile(r"(?<!\w)@\w+")
_TWPIC = re.compile(r"pic\.twitter\.com/\S+", re.I)


def normalize(text: str | None) -> str:
    """NFC-normalise, drop zero-width chars, collapse whitespace. Keeps all scripts intact."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = _ZW.sub("", text)
    return _WS.sub(" ", text).strip()


def text_hash(text: str) -> str:
    """Stable hash of a lightly-normalised text, used for exact/near-exact deduplication."""
    t = _WS.sub(" ", normalize(text).lower())
    return hashlib.blake2b(t.encode("utf-8"), digest_size=12).hexdigest()


# ---- script detection (zero-dependency language routing) -------------------------------
_SCRIPTS = [
    ("devanagari", 0x0900, 0x097F), ("bengali", 0x0980, 0x09FF), ("gurmukhi", 0x0A00, 0x0A7F),
    ("gujarati", 0x0A80, 0x0AFF), ("odia", 0x0B00, 0x0B7F), ("tamil", 0x0B80, 0x0BFF),
    ("telugu", 0x0C00, 0x0C7F), ("kannada", 0x0C80, 0x0CFF), ("malayalam", 0x0D00, 0x0D7F),
    ("arabic", 0x0600, 0x06FF), ("cjk", 0x4E00, 0x9FFF), ("hiragana", 0x3040, 0x30FF),
    ("hangul", 0xAC00, 0xD7AF), ("cyrillic", 0x0400, 0x04FF), ("thai", 0x0E00, 0x0E7F),
    ("georgian", 0x10A0, 0x10FF), ("latin", 0x0041, 0x024F),
]
# scripts that map to exactly one language we care about
SCRIPT_TO_LANG = {
    "bengali": "bn", "gurmukhi": "pa", "gujarati": "gu", "odia": "or", "tamil": "ta",
    "telugu": "te", "kannada": "kn", "malayalam": "ml",
}
INDIC_SCRIPTS = {"devanagari", "bengali", "gurmukhi", "gujarati", "odia", "tamil", "telugu",
                 "kannada", "malayalam"}


def dominant_script(text: str, sample: int = 600) -> str:
    """Return the dominant Unicode script among letters in the first `sample` characters."""
    counts: dict[str, int] = {}
    for ch in text[:sample]:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        for name, lo, hi in _SCRIPTS:
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
        else:
            counts["other"] = counts.get("other", 0) + 1
    return max(counts, key=counts.get) if counts else "none"


_LANGDETECT_READY = False


def detect_lang(text: str) -> str:
    """ISO-639-1 guess. Script rules first (exact for single-language scripts), then langdetect."""
    global _LANGDETECT_READY
    text = normalize(text)
    if len(text) < 3:
        return "und"
    script = dominant_script(text)
    if script in SCRIPT_TO_LANG:
        return SCRIPT_TO_LANG[script]
    try:
        from langdetect import DetectorFactory, detect

        if not _LANGDETECT_READY:
            DetectorFactory.seed = 0
            _LANGDETECT_READY = True
        code = detect(text)
    except Exception:
        return "und"
    code = {"zh-cn": "zh", "zh-tw": "zh"}.get(code, code)
    if script == "devanagari" and code not in {"hi", "mr", "ne"}:
        return "hi"
    if script == "arabic" and code not in {"ur", "ar", "fa", "ps", "sd"}:
        return "ur"
    return code


# ---- source-cue scrubbing ----------------------------------------------------------------
_DATELINE = re.compile(r"^\s*[A-Z][A-Za-z .,'/\-]{1,60}?\(\s*Reuters\s*\)\s*[-–—]*\s*")
_PUBLISHER = [
    re.compile(r"\(?\s*Reuters\s*\)?", re.I),
    re.compile(r"Thomson Reuters|Our Standards: The Thomson Reuters Trust Principles", re.I),
    re.compile(r"\b(21st century wire|featured image|image via|photo by|getty images?|"
               r"screenshot|image credit)\b", re.I),
]


def scrub_source_cues(text: str) -> str:
    """Remove publisher fingerprints (datelines, bylines, URLs, handles, image credits).

    Used for the *shortcut-robust* training condition; see research/ for the ablation showing
    how much accuracy is carried by these cues alone.
    """
    text = _DATELINE.sub("", text or "")
    for pat in _PUBLISHER:
        text = pat.sub(" ", text)
    text = _TWPIC.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _HANDLE.sub(" ", text)
    return _WS.sub(" ", text).strip()
