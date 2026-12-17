# Live data

No model is retrained. New fact-checks are added to the claim index, and new articles are run
through the existing verifier.

```bash
./update.sh                                              # both steps
.venv/bin/python -m fakenews.ingest.factchecks --dry-run # only show what is new
.venv/bin/python -m fakenews.ingest.news --per-feed 5    # only check articles
```

Restart the API (`./run.sh`) after an index update. Articles show up without a restart, at
`/latest` in the web app and `GET /v1/latest` in the API.

## Fact-checks

- Source: the Data Commons ClaimReview feed (about 200 MB per run). It does not include every
  publisher: check `--dry-run` output and the publishers you care about.
- Only reviews with a claim, a rating and a web address are added.
- The previous index files are kept in `models/claim_index/previous/`. To undo, copy them back.
- `models/claim_index_original/` (not made by the tool) is a frozen copy of the index from before
  the first update, which the saved evaluation results were measured on. Keep it for the paper.
- A full rebuild (`python -m fakenews.retrieval.index build`) starts from the old snapshot, so run
  the update again after it.

## News

- Feeds are listed in `feeds.txt`. Check each site's terms of use before adding it.
- A result is about one sentence matching a fact-checked claim. A news report that quotes a false
  claim will match it too, so it is not a judgement on the article.
- The newest 500 results are kept in `data/cache/news.db`.

## Schedule (optional, not installed)

```cron
30 3 * * * cd /path/to/Fake-News-Detection-System && ./update.sh >> data/cache/update.log 2>&1
```

The API still has to be restarted to see new fact-checks.
