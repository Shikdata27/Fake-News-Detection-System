"""Per-dataset loaders -> one harmonised schema (see fakenews.config.SCHEMA).

Label convention everywhere: y_fake = 1 means fake / false / misleading, 0 means credible / true.
Each loader records *what the label means* in `semantics`, because that differs across datasets
and is the root cause of several shortcut effects documented in the paper.
"""
from __future__ import annotations

import re

import pandas as pd

from fakenews.config import DATA_RAW, SCHEMA
from fakenews.data.download import OPENSOURCES_SAMPLE, local_dir
from fakenews.text import detect_lang, normalize

MIN_CHARS = 20


def _finish(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    df = df.copy()
    df["dataset"] = dataset
    for c in SCHEMA:
        if c not in df:
            df[c] = None
    df["text"] = df["text"].map(normalize)
    df["title"] = df["title"].fillna("").map(normalize)
    df = df[df["text"].str.len() >= MIN_CHARS]
    df["uid"] = [f"{dataset}:{i}" for i in range(len(df))]
    df["y_fake"] = df["y_fake"].astype(int)
    return df[SCHEMA].reset_index(drop=True)


# ------------------------------------------------------------------ English / article level
def load_isot() -> pd.DataFrame:
    root = DATA_RAW / "isot"
    fake = pd.read_csv(root / "Fake.csv").assign(y_fake=1)
    true = pd.read_csv(root / "True.csv").assign(y_fake=0)
    df = pd.concat([fake, true], ignore_index=True)
    df["text"] = df["text"].fillna("")
    df["group"] = "isot:" + df["subject"].astype(str)
    df["lang"], df["country"] = "en", "US"
    df["level"], df["semantics"] = "article", "source"
    return _finish(df[["title", "text", "y_fake", "group", "lang", "country", "level",
                       "semantics", "date"]], "isot")


# Domain-level labels from OpenSources/FakeNewsCorpus. Anything ambiguous is dropped, not guessed.
_OS_FAKE = {"fake", "conspiracy", "junksci", "rumor"}
_OS_REAL = {"reliable"}


def load_opensources(max_per_domain: int = 300) -> pd.DataFrame:
    if not OPENSOURCES_SAMPLE.exists():
        raise FileNotFoundError("run fakenews.data.download.sample_opensources() first")
    df = pd.read_parquet(OPENSOURCES_SAMPLE)
    df = df[df["type"].isin(_OS_FAKE | _OS_REAL)].copy()
    df["y_fake"] = df["type"].isin(_OS_FAKE).astype(int)
    df["text"] = df["content"].fillna("")
    df["group"] = "os:" + df["domain"].astype(str)
    df["lang"], df["country"] = "en", None
    df["level"], df["semantics"] = "article", "source"
    df["date"] = df["scraped_at"]
    # cap per domain so a few prolific sites cannot dominate (and to make domain-held-out CV fair)
    df = df.sample(frac=1, random_state=42).groupby("group").head(max_per_domain)
    return _finish(df[["title", "text", "y_fake", "group", "lang", "country", "level",
                       "semantics", "date"]], "opensources")


# ------------------------------------------------------------------ Indian languages
_MAITRY_LANG = {"Hindi": "hi", "Gujarati": "gu", "Marathi": "mr", "Telugu": "te"}


def load_indic_news() -> pd.DataFrame:
    """maitry30/Multilingual_Fake_News_Detection.

    NB: label 1 here = fact-check/debunk article ("viral", "false claim" ...), label 0 = ordinary
    news. So y_fake = label, and semantics = 'factcheck' (the text is the fact-checker's write-up).
    """
    p = local_dir("maitry30/Multilingual_Fake_News_Detection") / "misinformation_cleaned.csv"
    df = pd.read_csv(p)
    df["lang"] = df["language"].str.split("_").str[0].map(_MAITRY_LANG)
    df["y_fake"] = df["label"].astype(int)
    df["text"] = df["clean_text"]
    df["group"] = "indic:" + df["lang"]
    df["country"], df["level"], df["semantics"] = "IN", "article", "factcheck"
    return _finish(df[["text", "y_fake", "group", "lang", "country", "level", "semantics"]],
                   "indic_news")


def load_bangla() -> pd.DataFrame:
    """BanFakeNews-2.0 (Bangladesh). Label 1 = authentic, so y_fake = 1 - Label."""
    p = local_dir("hrshihab/BanFakeNews-2.0") / "All60Kdataset.csv"
    df = pd.read_csv(p)
    df["y_fake"] = 1 - df["Label"].astype(int)
    df["title"] = df["Headline"]
    df["text"] = df["Content"].fillna("")
    df["lang"], df["country"] = "bn", "BD"
    df["group"], df["level"], df["semantics"] = "banfake", "article", "content"
    return _finish(df[["title", "text", "y_fake", "group", "lang", "country", "level",
                       "semantics"]], "banfakenews")


def load_hindi_posts() -> pd.DataFrame:
    """Constraint@AAAI'21 Hindi hostility. Keep 'fake' vs 'non-hostile'; drop other hostility."""
    df = pd.read_parquet(local_dir("necrosyth/hindi-social-media-hostility-detection")
                         / "train.parquet")
    lab = df["Labels Set"].fillna("")
    keep_fake = lab.str.split(",").map(lambda xs: "fake" in xs)
    keep_real = lab.eq("non-hostile")
    df = df[keep_fake | keep_real].copy()
    df["y_fake"] = keep_fake[df.index].astype(int)
    df["text"] = df["Post"]
    df["lang"], df["country"] = "hi", "IN"
    df["group"], df["level"], df["semantics"] = "constraint_hi", "post", "content"
    return _finish(df[["text", "y_fake", "group", "lang", "country", "level", "semantics"]],
                   "constraint_hi")


def load_urdu() -> pd.DataFrame:
    root = local_dir("community-datasets/urdu_fake_news") / "data"
    df = pd.concat([pd.read_parquet(f) for f in sorted(root.glob("*.parquet"))],
                   ignore_index=True)
    df["y_fake"] = (df["label"] == 0).astype(int)  # ClassLabel: 0=Fake, 1=Real
    df["text"] = df["news"]
    df["lang"], df["country"] = "ur", "PK"
    df["group"], df["level"], df["semantics"] = "urdu_fake", "article", "content"
    return _finish(df[["text", "y_fake", "group", "lang", "country", "level", "semantics"]],
                   "urdu_fake")


# ------------------------------------------------------------------ claims (multilingual)
_XFACT_FAKE = {"false", "mostly false"}
_XFACT_TRUE = {"true", "mostly true"}


def load_xfact() -> pd.DataFrame:
    root = local_dir("utahnlp/x-fact") / "all_languages"
    frames = [pd.read_csv(f).assign(split=f.name.split("-")[0]) for f in sorted(root.glob("*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["label"].isin(_XFACT_FAKE | _XFACT_TRUE)].copy()
    df["y_fake"] = df["label"].isin(_XFACT_FAKE).astype(int)
    df["text"] = df["claim"].fillna("")
    df["group"] = "xfact:" + df["site"].astype(str)
    df["country"], df["level"], df["semantics"] = None, "claim", "content"
    df["date"] = df["claimDate"]
    df["lang"] = df["language"]
    return _finish(df[["text", "y_fake", "group", "lang", "country", "level", "semantics",
                       "date"]], "xfact")


# ------------------------------------------------------------------ ClaimReview (fact-check DB)
def claimreview_raw() -> pd.DataFrame:
    root = local_dir("SinclairSchneider/datacommons_org_factcheck") / "data"
    df = pd.read_parquet(next(root.glob("*.parquet")))
    df["publisher"] = df["reviewURL"].str.extract(r"https?://(?:www\.)?([^/]+)")[0]
    return df


_INDIA_PUBLISHERS = re.compile(
    r"(factly\.in|youturn\.in|factcrescendo\.com|logicallyfacts\.com|thequint\.com|vishvasnews\.com"
    r"|thip\.media|firstcheck\.in|newsmeter\.in|newschecker\.in|theprint\.in|amarujala\.com"
    r"|medicaldialogues\.in|urjanchaltiger\.in|boomlive\.in|altnews\.in|indiatoday\.in|\.in$)")
_NON_INDIA_FACTCRESCENDO = re.compile(r"(srilanka|cambodia|thailand|nepal|myanmar|bangladesh)\.")

# ordered: mixed -> fake -> true.  Non-English keywords cover the most frequent ratings.
_MIXED = re.compile(r"half|partly|part true|mixed|mixture|missing context|partial|parcial|unproven"
                    r"|unverified|needs context|cherry|exagger|outdated|old |sin contexto|"
                    r"not the whole story|kailangan ng konteksto|ಸಂದರ್ಭದಿಂದ|نیمه|ברובו|आंशिक|आधा", re.I)
_FAKE = re.compile(
    r"fals|fake|incorrect|wrong|hoax|fabricat|pants on fire|bogus|baseless|no evidence|mislead|"
    r"distort|manipulat|altered|doctored|scam|fraud|satire|untrue|not true|boatos|engan|enga[nñ]|"
    r"keliru|salah|hoaks|yanl|onwaar|nepravdiv|nadruk|falsch|faux|falso|fals[oa]|"
    r"नकली|फर्जी|झूठ|गलत|भ्रामक|फेक|भ्रमक|अफवाह|फर्ज़ी|"
    r"பொய்|தவறு|தவறான|போலி|"
    r"అబద్ధ|తప్పు|తప్పుడు|నకిలీ|"
    r"തെറ്റ്|വ്യാജ|"
    r"মিথ্যা|মিছা|ভুল|ভ্রান্ত|"
    r"खोट|चुकीच|"
    r"نادرست|گمراه|شاخ.?دار|کذب|جھوٹ|غلط|"
    r"كاذب|زائف|مضلل|خاطئ|"
    r"錯誤|不實|誤り|虚假|误导|謬誤|偽|"
    r"ложь|фейк|неправда|ತಪ್ಪು|ಸುಳ್ಳು|ভ্রান্তিকৰ|ভ্ৰান্তিকৰ|বিভ্ৰান্তিকৰ|לא נכון|غير صحيح|تضليل|كذب|خطأ|"
    r"不正確|sesat|fałsz|hindi totoo|netočno|unsupported|dezinformacija|مش حقيقي", re.I)
_TRUE = re.compile(r"^\W*(true|correct|accurate|verdadeir|verdader|cierto|correcto|verdad|"
                   r"mostly true|largely true|vero|waar|real|सच|सही|உண்மை|నిజం|ശരി|সত্য|درست|صحيح|真|正確)\W*$",
                   re.I)


def normalise_rating(r: str | None) -> str:
    """Map a free-text ClaimReview rating to {false, mixed, true, unknown}."""
    if not r or not str(r).strip():
        return "unknown"
    r = str(r).strip()
    if _TRUE.search(r):
        return "true"
    if _MIXED.search(r):
        return "mixed"
    if _FAKE.search(r):
        return "false"
    return "unknown"


def load_claimreview(drop_mixed: bool = True) -> pd.DataFrame:
    df = claimreview_raw()
    df["verdict"] = df["reviewRating"].map(normalise_rating)
    df = df[df["verdict"].isin(["false", "true"] if drop_mixed else ["false", "true", "mixed"])]
    df = df[df["claimText"].fillna("").str.len() >= MIN_CHARS].copy()
    df["y_fake"] = (df["verdict"] == "false").astype(int)
    df["text"] = df["claimText"]
    df["lang"] = df["claimText"].map(detect_lang)
    ind = df["publisher"].fillna("").map(
        lambda p: bool(_INDIA_PUBLISHERS.search(p)) and not _NON_INDIA_FACTCRESCENDO.search(p))
    df["country"] = ind.map({True: "IN", False: None})
    df["group"] = "cr:" + df["publisher"].astype(str)
    df["level"], df["semantics"] = "claim", "content"
    df["date"] = df["reviewDatePublished"]
    return _finish(df[["text", "y_fake", "lang", "country", "group", "level", "semantics",
                       "date"]], "claimreview")


LOADERS = {
    "isot": load_isot,
    "opensources": load_opensources,
    "indic_news": load_indic_news,
    "banfakenews": load_bangla,
    "constraint_hi": load_hindi_posts,
    "urdu_fake": load_urdu,
    "xfact": load_xfact,
    "claimreview": load_claimreview,
}
