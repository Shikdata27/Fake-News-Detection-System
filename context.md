# Project context: Fake-News-Detection-System

What this project is, what has been built, what was decided and what is left. Rebuilt on 2026-12-18 from the earlier Claude Code chats (VS Code on Windows, 12–17 Dec 2026) and the current repo.

---

## 1. Goal

- **Product:** an industry-ready, India-first, multilingual misinformation checker. It handles Hindi and English first, plus world news.
- **Delivery:** a **web app plus a public API**.
- **Research:** a **publishable research paper** built on the same experiments. The paper comes second to the product, but it must be credible to organisations, customers and conferences.
- **Compute:** there is no NVIDIA GPU locally. GPU work (fine-tuning) runs on **Colab or Kaggle**.

### Ground rules (decided with the owner)
- **Never output a "real news" or "true" verdict.** The system shows matching fact-checks, or says it found none ("This does not mean it is true").
- **Honest evaluation is the contribution.** Never quote in-dataset accuracy as the headline. Report source-held-out, cross-dataset and baseline-corrected numbers, and flag differences in label meaning when mixing datasets.
- **One phase at a time.** Stop after each phase and wait for approval before committing, pushing, merging or starting the next one. Never start React without approval.
- Ask questions when a decision belongs to the owner.

---

## 2. History

| Date | What happened | Commit |
|---|---|---|
| 12 Dec | Audit of the original app. Its 98–99% accuracy came from dataset shortcuts (see §5). | |
| 12–13 Dec | 8 public datasets combined into one corpus (242k rows, 58 languages). Fact-check index built. FastAPI service, Streamlit UI (EN/HI) and research scripts 01–07 written. Paper drafted. | `932a031` "Rebuild as a multilingual, evidence-first misinformation checker" |
| 13 Dec | Environment cleanup: `.venv_fixed` became the standard environment, and the broken `.venv` and `.venv_new` were deleted. Dockerfile, CI and README fixed. | `b925614` |
| 16 Dec | Full technical audit (report: https://claude.ai/artifact/RPGoDT83gFkZpPVT7Sdacg, private). Phased plan approved (§7). | |
| 16 Dec | **Phase 0** (backup and tag) and **Phase 1** (NLI validation, safer URL fetching). | `f876735` |
| 16 Dec | **Phase 1.5 review** found that denials and rebuttals were still flagged. **Phase 1 fix-up**: strict same-wording verdict rule. | `d087556` |
| 16 Dec | **Phase 2**: typed `/v1` API contract, PDF upload, shared PDF reader. | `f1f8f70` |
| 17 Dec | Phase 2 pushed and merged as PR #1. | merge `9953073` |
| 17–18 Dec | Project moved from Windows (`C:\Users\Lenovo\Desktop\Fake-News-Detection-System`) to Linux. History rewritten to remove `Co-Authored-By: Claude` lines (commit IDs changed). Commit "New changes" converted line endings from CRLF to LF and **deleted `.github/workflows/ci.yml`**. Merged as PR #2. | `4da7400`, merge `ebc8eb5` |

The commit IDs above for 12–17 Dec are from before the history rewrite. The current IDs are: `d9060f5` (rebuild), `abda7c2` (setup and CI), `789f5f3` (Phase 1), `b37f6f3` (fix-up), `f76ff66` (Phase 2).

**Current state:** `main` is at `ebc8eb5`, and branch `phase-2-api-contract` is at `4da7400`. Phase 3 (React) was approved and built on 2026-12-18 on branch `phase-3-react` (see §7); it is not committed, and Phase 4 is not approved.

---

## 3. Repository layout

```
src/fakenews/          backend package (do NOT move: model paths depend on file location)
  service/             api.py, web.py, pipeline.py, stance.py, claim_match.py, contract.py,
                       schemas.py, fetch.py, pdf.py, source.py, openapi.py
  retrieval/           index.py (claim index; computes index_id)
  models/              credibility model code (do NOT rename CredibilityModel or its module:
                       credibility.joblib pickles depend on it)
  data/                loaders.py and corpus building
  eval/                metrics, leakage-aware splits
frontend/              React web app (see frontend/README.md)
app/streamlit_app.py   new Streamlit UI (EN/HI), imports Python code directly, not the API
research/01..09        experiment scripts (results go to results/*.json)
results/               metrics JSON; the paper's tables are generated from these
paper/                 main.tex, refs.bib, tables_generated_*.tex (never compiled)
docs/                  DATASHEET.md, openapi.json
notebooks/colab_finetune.md   GPU fine-tuning runbook
tests/                 pytest suite
Dockerfile, pyproject.toml, README.md

Legacy v1 (archive later, with approval): fake_news_web_app.py, utils/, train_advanced_model.py, check_env.py

Not in git: models/ (claim_index, credibility.joblib, source_flags.json), data/ (raw, processed),
            Fake.csv, True.csv, *.pkl, .venv_fixed/
```

---

## 4. How it works

**Pipeline** (`src/fakenews/service/pipeline.py`):

1. **Claim retrieval:** the input is split into sentences and searched against a **ClaimReview fact-check index** using `multilingual-e5-small` embeddings.
   - The index has 89,354 fact-checks, 34,640 of them from Indian publishers (Factly, YouTurn, FactCrescendo, Vishvas News and others).
   - 81% of them are rated false and only 2.4% true.
   - The cosine similarity threshold is **0.90**.
2. **NLI validation** (`stance.py`): `mDeBERTa-v3-base-mnli-xnli` (about 550 MB) checks agreement and contradiction.
3. **Strict verdict rule** (`claim_match.py`): a `rated_false`, `rated_true` or `ratings_conflict` verdict requires the **same wording** as the checked claim (ignoring case and punctuation), no denial word and no contradiction. Model agreement alone gives "possibly related". This rule was chosen because the NLI model cannot confirm two claims are identical: "cow urine cures corona" matched an *alcohol* claim at 0.999.
4. **Denial detection:** a word list in English, Hindi and Hinglish. It can only withhold a verdict.
5. **Source reputation** (`source.py`): exact host match, so `bbc.com.evil.site` does not inherit the BBC's score.
6. **Writing-style classifier** (`credibility.joblib`, calibrated logistic regression on TF-IDF): **advisory only**. It never clears an item and never decides the verdict.

**API** (`/v1`, changed in place; there are no known external users):
- `POST /v1/verify` takes text (up to 20,000 characters) and/or a URL. `POST /v1/verify/pdf` takes a PDF of up to 5 MB and 30 pages. `GET /health` reports `components` and `degraded`, and returns 503 if the service can't answer.
- Responses are typed: `schema_version`, `request_id`, `verdict`, `reason`, `message`, `input`, `evidence[]`, `signals`, `warnings[]` and `meta` (with `index_id`).
- Allowed `verdict` and `reason` combinations:

  | `verdict` | Allowed `reason` |
  |---|---|
  | `rated_false`, `rated_true`, `ratings_conflict` | `same_wording` |
  | `none` | `possible_match`, `denial_detected`, `conflicting_text`, `says_opposite`, `rating_unclear`, `not_confirmed`, `no_candidates`, `validator_unavailable` |

  The response schema itself rejects any other combination.
- Errors share one shape: `{"error": {code, message, request_id, details}}`.
- CORS is closed by default; allowed origins are listed in `FN_CORS`, and a wildcard stops the server from starting.
- URL fetching is SSRF-safe: every redirect is checked, every resolved address must be public, the connection is pinned to the checked IP, and size and time are limited.
- `docs/openapi.json` is the contract (valid OpenAPI 3.1), and the TypeScript types generated from it compile with `strict`.

---

## 5. Research findings (in `results/*.json`)

- **ISOT shortcut:**
  - A one-word "Reuters" rule scores 99.2%, and the `subject` column alone scores 100%.
  - 21% of the test set leaks from duplicates.
  - `True.csv` contains "Reuters" in 99.8% of rows, against 1.3% in `Fake.csv`.
- **Transfer AUROC:**
  - ISOT → OpenSources: 0.709.
  - Indic-news → Constraint-Hindi: 0.383. The label meanings differ between these datasets.
  - X-Fact: 0.798 on a random split against 0.509 with held-out fact-checking sites.
  - ClaimReview: 0.856 against 0.698.
- **Leave-one-dataset-out (English):**
  - AUROC: ISOT 0.898, OpenSources 0.704, claims 0.595.
  - Platt calibration helped 2 of the 3 and made claims worse (ECE 0.274 → 0.324).
- **Retrieval:**
  - Below 0.90 cosine, a retrieved verdict does no better than always answering "false". At 0.90 it gains +3.4 points.
  - At 0.92, accuracy is 0.991 against a 0.891 baseline, with 3.7% coverage.
  - The Hindi and Indic retrieval evaluation is uninformative because almost all labels are "false". A balanced Indic test set is needed.
- **Phase 1 trust evaluation** (54 hand-written cases): false flags went from 11/35 to 2/35. **Do not put these numbers in the paper:** the cases were written after searching the index for the same topics. The Phase 1.5 review showed that framing denials still got flagged 71/98 (Hindi) and 29/90 (English).
- **After the fix-up** (constructed stress tests in `research/stress_cases.tsv` and `results/stress_eval_*.json`): false positives went from 15/37 to 0/37 and false negatives from 8/28 to 18/28. This is a deliberate safety-over-recall trade-off. Those zeros follow from the design; they don't show the system understands denial.

---

## 6. Known limitations (still open)

**Verification**
- **Wrong fact-check:** a claim with a swapped subject can still match a different fact-check and be shown as "possibly related" (5/13 swapped cases).
- **Missed verdicts:** paraphrases, translations, questions and Hinglish rewordings get no verdict.
- **Near misses:** some claims score just under 0.90 even against their own wording (0.895 in one example).
- **Forwarded messages:** extra forwarding lines or hard line breaks can withhold a verdict.
- **Built-in examples:** none gets a verdict, and the Hindi one finds no fact-check.
- **Index content:** it has only 2 true-rated Hindi claims (against 1,035 English), and it is stale: it has almost nothing after November 2025.
- **Hindi UI text:** it needs a native speaker's review.

**Service**
- **Access control:** there is no authentication, and the rate limit is held in memory per IP address.
- **Speed:** it is slow on CPU. A 20,000-character article takes about 15 s, and 4 at once take about 75 s. There is no queue, and PDF parsing has no time limit.
- **Reproducibility:** the retrieval model's version isn't pinned, so `index_id` alone doesn't guarantee identical results.
- **Not built or checked:** the Docker image has never been built, and the UIs were tested automatically but not checked by eye.
- **CI:**
  - `.github/workflows/ci.yml` was **deleted in commit `4da7400`**. Check whether that was intended.
  - When it existed, it skipped the real-model tests.
- **No real-time ingestion:** there are no RSS feeds, news APIs or scheduler; real-time news was never built.

**Legacy app** (`fake_news_web_app.py`): it uses the ISOT-trained PassiveAggressive model and calls fabricated text "closer to REAL". It is kept only until it's retired.

---

## 7. Roadmap (approved 2026-12-16)

| Phase | Work | Status |
|---|---|---|
| 0. Safety | Back up untracked files, tag the commit | Done (backup: `C:\Users\Lenovo\Desktop\fnd-backup-phase0-2026-12-16`, 2.2 GB, on Windows; tag `pre-phase1-2026-12-16` was local to the Windows repo) |
| 1. Trust | NLI validation, strict verdicts, SSRF fix | Done |
| 2. API | Typed contract, PDF endpoint, CORS, errors | Done, merged |
| **3. React** | `frontend/` beside `src/`: React + TypeScript + Vite, TanStack Query, React Router, Tailwind + shadcn/ui, react-i18next, `openapi-typescript`, Vitest / Testing Library / Playwright | Done, merged as PR #3 |
| 4. Real-time | `fakenews.ingest`: Data Commons fact-check feed into the index, RSS articles through the verifier, `GET /v1/latest`, Latest page (docs/LIVE_DATA.md) | **Built on `phase-4-realtime`, uncommitted, awaiting review** |
| 5. Deploy | Docker build, authentication, logging, monitoring, staging | Not started |
| 6. Retire | Archive both Streamlit UIs | Not started |

### Research to-do
1. Run the Colab or Kaggle fine-tunes (MuRIL, XLM-R) with `research/06_finetune_transformer.py` and `notebooks/colab_finetune.md`, then fill the paper's TODO tables.
2. Run with 3+ random seeds and add bootstrap confidence intervals.
3. Human annotation:
   - a balanced Indic test set;
   - 500 retrieval pairs;
   - an audit of 300 normalised ratings;
   - a second Hindi-speaking labeller.
4. Redo the trust evaluation with real forwarded messages and a check that the *correct* fact-check matched.
5. Verify `refs.bib` entry by entry (it was written from memory), and describe the NLI step in the paper.
6. Compile the paper; there is no LaTeX on the original machine. Pick a venue after checking current CFPs, for example ACL/EMNLP workshops, FIRE, ICON or CODS-COMAD.
7. Collect more Indian-language data that is verified true.
8. Later: WhatsApp and other channels.

---

## 8. Environment and gotchas

- **Python:** 3.11+ is required. Linux has 3.12.3.
- **`.venv_fixed`:** this was the standard environment on Windows (Python 3.12, editable install). The copy in this folder is a **Windows venv** (it has `Scripts/` and `Lib/`) and does not work on Linux. Create a new Linux venv:
  ```bash
  python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[app,dev]"
  ```
- **Pinned and minimum versions:**
  - **scikit-learn must stay 1.8.x.** The PassiveAggressive pickles fail on 1.10, and `credibility.joblib` fails on 1.6 and older.
  - `urllib3>=2.8.1` and `pypdf>=7.4.0`, both for security advisories.
- **transformers 5** loads float16 checkpoints as float16 on CPU, which is about 10× slower. Call `.float()`.
- **pandas 3:** `groupby(...).apply` drops the grouping column. Use shuffle-and-head instead.
- **Indic output on Windows:** set `PYTHONIOENCODING=utf-8`.
- **Upgrades:** stop running Streamlit processes before upgrading packages, or the install can fail or be corrupted.
- **Hardware:** Intel Core Ultra 5 125H, 15.6 GB RAM, no NVIDIA GPU.
- **Pickle safety:** load only your own pickle files.
- **Git LFS:** the old repo had a Git LFS pre-push hook, but the project does not use LFS.
- **Linux setup (2026-12-18):** Node 26 is in `~/.local/opt`. `python3-venv` is not installed, so `python3 -m venv` cannot add pip (`sudo apt install python3.12-venv`). No working Python environment exists yet.
- **Index update (2026-12-18):** 89,354 → 99,221 fact-checks. The old index is frozen in `models/claim_index_original/`; the saved `results/*.json` were measured on it. Stress and trust results were unchanged on the new index. Trust recall under the strict rule is 0/19 (the saved `trust_eval_after.json` predates that rule).
