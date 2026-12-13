# Fake News Detection System (multilingual, India-first)

Misinformation checking for Indian languages and global news, built on three ideas:

1. **Evidence first.** Match claims against 89k professionally fact-checked claims (34.6k from Indian
   publishers) with cross-lingual retrieval (multilingual-E5). A Tamil claim can retrieve an English
   BBC debunk.
2. **Honest classification.** A calibrated writing-style classifier, reported with source-held-out
   evaluation, that can raise a flag but never clears an item. The system never says "real".
3. **Explainable.** Matched fact-checks, source reputation (exact-host matching) and the words
   that drove the style score. English/Hindi interface.

> The legacy app (`fake_news_web_app.py`, `train_advanced_model.py`, `utils/`) is **deprecated**: its
> 98% accuracy is mostly dataset artifacts (see `research/01_leakage_audit.py`). Keep or delete it; nothing
> new depends on it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,app,embeddings]"
python -m fakenews.data.build                               # downloads public data -> data/processed
python -m fakenews.retrieval.index build                    # ~45 min on CPU, one-off -> models/claim_index
python research/05_train_credibility.py                     # -> models/credibility.joblib
pytest                                                      # 69 tests (end-to-end ones need the index)

streamlit run app/streamlit_app.py                          # web UI
uvicorn fakenews.service.api:app --port 8000                # API: POST /v1/verify {"text"|"url"}
```
ISOT (`Fake.csv`, `True.csv`) goes in `data/raw/isot/` (or the repo root).
Docker: see `Dockerfile` (models are mounted, not baked in). *Not yet built or tested in this repo.*

## Layout

```
src/fakenews/
  text.py          normalisation, script/language detection, source-cue scrubbing
  data/            download.py · loaders.py (8 sources -> one schema) · build.py
  eval/            splits.py (random / group-held-out) · metrics.py (AUROC, ECE, Brier)
  models/          baselines.py · credibility.py (word+char TF-IDF LR, Platt, explanations)
  retrieval/       index.py (e5 embeddings over ClaimReview, exact cosine search)
  service/         pipeline.py (evidence > source > style) · source.py · fetch.py (SSRF-safe) · api.py
app/               Streamlit UI (English/Hindi)
research/          numbered, reproducible experiments -> results/*.json, figures
paper/             main.tex, refs.bib, generated tables (research/07_make_tables.py)
notebooks/         colab_finetune.md (MuRIL / XLM-R on a free GPU)
docs/DATASHEET.md  what is in the corpus and what is wrong with it
```

## Key findings (all in `results/`)

| | In-dataset | Realistic |
|---|---|---|
| English, train ISOT -> test OpenSources (AUROC) | 1.000 | 0.709 |
| Hindi, train Indic-news -> test Constraint-Hi (AUROC) | 1.000 | 0.383 |
| X-Fact, random vs held-out fact-checker site (AUROC) | 0.798 | 0.509 |
| ISOT: the rule "contains Reuters", no ML | - | 99.2 % acc |
| Fact-check retrieval vs "always false" baseline | | no gain below cosine 0.90; clear gain at >= 0.92 (3.7 % coverage) |

## Known limitations
No GPU/transformer results yet; Indian-language evaluation is limited by the lack of verified-*true*
claims; the retrieval test cannot separate a good matcher from a constant in Hindi. See the paper's
limitations section and `docs/DATASHEET.md`.
