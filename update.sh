#!/usr/bin/env bash
# Add new fact-checks to the index, then check new news articles. Restart ./run.sh afterwards.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
.venv/bin/python -W ignore -m fakenews.ingest.factchecks
.venv/bin/python -W ignore -m fakenews.ingest.news
