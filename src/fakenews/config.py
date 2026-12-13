"""Central paths and constants. Everything reproducible hangs off SEED."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

for _p in (DATA_RAW, DATA_PROC, RESULTS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# Unified schema produced by every dataset loader.
#   y_fake    : 1 = fake / misleading / false,  0 = credible / true
#   level     : article | post | claim
#   semantics : what the *positive label* literally means
#       content   -> the text itself is the fake item (claim/post/article judged false)
#       factcheck -> the text is a fact-checker's write-up debunking something
#       source    -> label inherited from the publishing domain's reputation
SCHEMA = [
    "uid", "dataset", "text", "title", "y_fake", "lang", "country",
    "level", "semantics", "group", "date",
]
