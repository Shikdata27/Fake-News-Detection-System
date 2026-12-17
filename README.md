# Fake News Detection System
### Multilingual, India-First Misinformation Detection

## Overview

The Fake News Detection System is an AI-powered misinformation analysis project designed to support evidence-based news verification across Indian languages and global news sources.

The project combines traditional Machine Learning and Natural Language Processing (NLP) techniques with multilingual retrieval, claim verification, writing-style analysis, and explainability.

Its primary objective is to help users investigate potentially misleading news through evidence and transparent analysis rather than relying on a simple real-or-fake prediction.

## Key Features

### 1. Evidence-First Verification
- Matches submitted claims against a collection of professionally fact-checked claims.
- Supports cross-lingual retrieval.
- Uses multilingual embeddings for semantic matching.
- Similarity only finds candidates. A verdict is shown only when your wording matches the checked claim, nothing in your text disputes it, and a multilingual NLI model sees no contradiction.
- A fact-check the NLI model merely judges to agree is shown as **possibly related**, and the result stays *inconclusive*. Paraphrases and cross-language matches fall in this group.
- The NLI model (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, about 550 MB) is downloaded from Hugging Face on first start.

### 2. Honest Classification
- Includes a calibrated writing-style classifier.
- Uses source-held-out evaluation.
- A classification flag indicates potential concern, not confirmed misinformation.
- The system does not automatically declare a news article as real.

### 3. Explainable Analysis
- Provides matched fact-check evidence.
- Considers source reputation and exact-host matching.
- Highlights words and features contributing to writing-style scores.

### 4. Multilingual Interface
- English and Hindi interface.
- Designed with Indian-language misinformation analysis in mind.

### 5. Legacy Machine Learning Pipeline
- News classification using NLP.
- Text preprocessing and feature extraction.
- TF-IDF and CountVectorizer-based representations.
- Machine Learning-based prediction.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF / CountVectorizer
- Multilingual Embeddings
- Streamlit
- FastAPI

## Datasets

### Legacy Classification Datasets
- `Fake.csv` – Contains fake news records.
- `True.csv` – Contains real news records.

### Evidence and Fact-Checking Data
The updated system uses a fact-checking collection described in the project documentation as containing approximately 89K professionally fact-checked claims, including approximately 34.6K claims from Indian publishers.

The exact dataset composition and preprocessing details should be verified against the repository's data documentation.

## How It Works

1. User submits a news article or claim.
2. Text preprocessing and language handling are performed.
3. Relevant evidence is retrieved using multilingual semantic search.
4. Source information and writing-style signals are analysed.
5. The system presents available evidence and an explainable assessment.

## Quick Start

Requires Python 3.11 or newer (developed and tested on 3.12). Create a virtual environment:

```bash
python -m venv .venv_fixed
```

Activate it on Windows:

```bash
.venv_fixed\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source .venv_fixed/bin/activate
```

Install the project (editable) with the extras you need:

```bash
python -m pip install -e ".[app,embeddings,dev]"
```

| Extra | Provides |
|---|---|
| `app` | Streamlit UI and FastAPI service |
| `embeddings` | `torch`, `sentence-transformers` and `transformers` for claim retrieval and validation |
| `legacy` | `plotly` for the deprecated `fake_news_web_app.py` |
| `research` | `matplotlib`, `torch`, `transformers` for the scripts in `research/` |
| `dev` | `pytest`, `ruff`, `httpx`, `jsonschema`, `openapi-spec-validator` |

`scikit-learn` is pinned to 1.8.x on purpose: the legacy `.pkl` models cannot be loaded on 1.10+, and `models/credibility.joblib` cannot predict on 1.6 or older. See the comment in `pyproject.toml`.

Run:

```bash
streamlit run app/streamlit_app.py                  # web UI
uvicorn fakenews.service.api:app --port 8000        # API
streamlit run fake_news_web_app.py                  # legacy UI (needs the "legacy" extra)
pytest                                              # tests
```

## HTTP API

```bash
uvicorn fakenews.service.api:app --port 8000
```

| Endpoint | Input |
|---|---|
| `POST /v1/verify` | JSON with `text` (up to 20,000 characters), `url`, or both |
| `POST /v1/verify/pdf` | Multipart form, field `file` (up to 5 MB; the first 30 pages). The Streamlit app reads PDFs the same way, without the 5 MB limit |
| `GET /health` | `ok`, `degraded` (no verdicts possible) or `unavailable` (HTTP 503) |

- The contract is [docs/openapi.json](docs/openapi.json); interactive docs are at `/docs`. After changing `schemas.py` or a route, run `python -m fakenews.service.openapi`.
- TypeScript types: `npx openapi-typescript docs/openapi.json -o api-types.ts`.
- Switch on `verdict` and `reason`, not on `message`. A verdict other than `none` always has reason `same_wording`. `model_scores` are not probabilities of truth.
- Errors are `{"error": {"code", "message", "request_id", "details"}}`.
- **Browsers on another origin are refused by default.** List exact origins in `FN_CORS`, for example `FN_CORS=http://localhost:5173`. Wildcards stop the server from starting.
- `FN_RATE_PER_MIN` (default 30) limits requests per client address. There is no authentication.

## Project Structure

The repository contains components for:

- `app/` – Streamlit user interface.
- `api/` – API services.
- `data/` – Data processing and datasets.
- `models/` – Classification and evidence models.
- `research/` – Research experiments and evaluation.
- `retrieval/` – Evidence retrieval and semantic search.
- `service/` – Processing pipelines and source analysis.
- `notebooks/` – Research and fine-tuning notebooks.
- `paper/` – Research paper and supporting material.
- `docs/` – Project documentation.

Refer to the actual repository for the complete directory structure and module names.

## Evaluation and Limitations

The legacy model's previously reported 98% accuracy should not be interpreted as reliable real-world performance without considering dataset leakage and evaluation methodology.

The updated project documents a source-held-out evaluation approach and emphasises evidence-based verification.

Important limitations:

- A writing-style score does not establish whether a claim is true or false.
- Retrieved evidence may be incomplete.
- "Possibly related" fact-checks can be about a different claim: the NLI model treats some substituted subjects (cow urine for alcohol, fish for chicken) as the same claim.
- Denial words are detected in English, Hindi and romanised Hindi only. Romanised Hindi claims are usually not matched at all.
- `research/stress_cases.tsv` holds constructed stress tests of these failure modes (`results/stress_eval_after.json`). They do not measure real-world performance. `results/trust_eval_*.json` were measured before the matching-wording rule and do not describe the current behaviour.
- Source reputation is not proof of factual accuracy.
- The system should support human verification rather than replace professional fact-checking.

## Future Improvements

- Improve multilingual retrieval.
- Expand fact-checking coverage.
- Improve evaluation across languages and sources.
- Enhance evidence explanations.
- Improve real-world deployment and API integration.

## Author

**Shikhar Shukla**

## Support

If you find this project useful, consider giving it a star on GitHub.