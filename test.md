# Testing guide

How to check that the system works, and what the results mean. Run everything from the repository root.

## 1. Setup (once)

```bash
sudo apt install python3.12-venv
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[embeddings,app,dev]"
npm --prefix frontend install
cd frontend && npx playwright install chromium && cd ..
```

Needs Node 22.12 or newer. `models/claim_index/` and `models/credibility.joblib` are not in git and
must be present. The first API start downloads the retrieval and validation models.

## 2. Automated tests

| What | Command | Needs running app | Result on 2026-12-18 |
|---|---|---|---|
| Backend | `.venv/bin/python -m pytest -p no:warnings` | No | 362 passed, 11 expected failures (about 2.5 min) |
| Frontend types | `npm --prefix frontend run typecheck` | No | pass |
| Frontend components | `npm --prefix frontend test` | No | 10 passed |
| Browser, desktop and mobile (API mocked) | `npm --prefix frontend run e2e` | No | 6 passed |
| Smoke test, real API and models | `.venv/bin/python tests/smoke.py` | Yes | 7 checks passed |

For the smoke test, start the app with `./run.sh` in one terminal and run the test in another.
Add `--link https://...` (a real news article) to test URL checking too.

"Expected failures" (xfail) are cases the tests mark as not working yet.

## 3. Model behaviour

The smoke test shows that the system behaves as designed. It does not measure accuracy. These two
scripts run the real models on hand-written cases. Always pass a new name, or you overwrite the
saved results.

```bash
.venv/bin/python research/09_stress_eval.py --label mycheck
.venv/bin/python research/08_trust_eval.py --tag mycheck
```

### Stress test (denials, rebuttals, swapped subjects, paraphrases)

| Measure | 2026-12-18 |
|---|---|
| Verdict given when it should not be | 0 of 37 |
| No verdict when there should be one | 18 of 28 |

Same as `results/stress_eval_after.json`.

### Trust evaluation (54 test cases)

| Measure | Saved `trust_eval_after.json` | 2026-12-18 |
|---|---|---|
| False claims flagged (of 19) | 16 | **0** |
| Wrongly flagged (of 35) | 2 | 0 |

The saved file is from before the strict same-wording rule. With that rule, **none of these false
claims gets a verdict**. Do not quote the saved recall (0.84) as current behaviour.

Both sets are small and hand-written. Neither says how the system performs on real traffic.

## 4. Manual checks in the browser

Start with `./run.sh` and open http://localhost:5173.

| Try | Expected |
|---|---|
| The three example claims | Related fact-checks or none, no verdict |
| The exact wording of a claim from a shown fact-check | Usually a rated verdict |
| The same claim after "It is not true that" | No verdict |
| An everyday sentence | "No matching fact-check found" |
| A news article link | Article title and a result |
| A PDF with selectable text; a scanned PDF | A result; an error saying no text was found |
| हिन्दी button, Limits page, a phone-sized window | Hindi interface, limits list, no sideways scrolling |
| Stop the API while the page is open | Banner saying the service cannot be reached (within a minute) |

No result should ever say a text is true or real just because nothing matched.

## 5. Problems

| Message | Fix |
|---|---|
| `port 8000 is already in use` | Another copy is running; stop it first |
| Health shows `degraded` | The validation model did not load; check the API output |
| `InconsistentVersionWarning` from scikit-learn | Expected: the model was saved with 1.10, and 1.8 is pinned on purpose (see `pyproject.toml`) |
| Link checks fail | The site may block automated requests; try another article |

## 6. Not tested yet

- Checking a real article link against the running app.
- Speed and load.
- The Docker image.
- Hindi wording (needs a native speaker).
