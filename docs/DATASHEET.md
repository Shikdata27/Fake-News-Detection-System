# Corpus datasheet

Built by `python -m fakenews.data.build`. Numbers below are produced by that script
(`results/datasheet.json`); regenerate rather than edit by hand.

**259,442 rows · 59 languages · 8 sources** after exact de-duplication (within and across sources).
Label convention everywhere: `y_fake = 1` means fake / false / misleading.

| Source | Rows | % fake | Level | Languages | What the positive label *means* | Groups |
|---|---:|---:|---|---|---|---:|
| ISOT | 38,613 | 45.1 | article | en | Source reputation (Reuters vs. flagged sites) | 7 subjects |
| OpenSources (sampled) | 15,141 | 51.4 | article | en | Domain-level label (fake/conspiracy/junksci/rumor vs reliable) | 188 domains |
| Indic news (maitry30) | 49,425 | 61.1 | article | hi, gu, te, mr | **Fact-checker's debunk write-up** vs ordinary news | 4 |
| BanFakeNews-2.0 | 57,860 | 16.2 | article | bn (Bangladesh) | Annotated fake vs authentic | 1 |
| Constraint-Hindi | 4,192 | 27.3 | post | hi | Fake-news posts vs non-hostile posts | 1 |
| Urdu fake news | 894 | 44.6 | article | ur | Handcrafted fake vs real | 1 |
| X-Fact | 22,086 | 63.5 | claim | 25 | Fact-checker verdict (false/mostly false vs true/mostly true) | 32 sites |
| ClaimReview (Data Commons) | 73,097 | 97.1 | claim | 55 | Fact-checker verdict, normalised from free-text ratings | 372 publishers |

~34.6k of the 89k ClaimReview records (32.5k of the 73k used for classification) are from India-based fact-checkers (Factly, YouTurn, FactCrescendo, Vishvas
News, The Quint, Logically, Newschecker, NewsMeter, Amar Ujala, …) across en, te, hi, ta, ml, bn, kn,
mr, gu, ur, pa.

## Known issues (read before training on this)

1. **Label semantics differ.** `semantics` ∈ {`source`, `content`, `factcheck`}. Mixing them in one
   training set without care teaches the model the *dataset*, not misinformation. Example:
   Indic-news → Constraint-Hindi AUROC is **0.38** (below chance).
2. **Class imbalance in fact-check data.** Fact-checkers publish debunks, so ClaimReview is 97% false.
   It is excellent as a *retrieval index* of verified claims but not as a balanced classifier set.
3. **Shortcuts.** ISOT can be solved by the `subject` field (100%) or the word "Reuters" (99.2%);
   duplicates leaked 21% of the test set under the original protocol. Indic-news "real" vs "fake" is
   separable by fact-check phrasing ("viral", "false claim").
4. **Indian-language coverage is uneven.** Hindi has 4 sources, Bangla 1 article source, others
   (Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam) have claims but few verified-*true*
   examples. A balanced, multi-source Indian-language benchmark does not yet exist publicly; building
   one is part of the research plan.
5. **Temporal and topical skew.** ISOT is US politics 2016–17; Indic-news mixes 2018–2023.
6. **OpenSources** is domain-labelled, sampled by random byte-range from a 20 GB file, capped at 300
   articles per domain, and keeps only unambiguous types.
7. **Language IDs** for ClaimReview are inferred (script rules + `langdetect`); short claims can be
   mislabelled.

## Licences
Each source keeps its own licence (see the original dataset cards); this repo redistributes none of
the raw data. `data/` is git-ignored and rebuilt by the scripts.
