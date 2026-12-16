"""Does the pipeline say "debunked" only when it should?

    python research/08_trust_eval.py --tag after [--split dev|test|all]

Cases live in research/trust_eval_cases.tsv. Each is either `flag` (a false claim that has a
matching fact-check in the index) or `no_flag` (true, negated, opposite, unrelated, gibberish).
"Flagged" means assessment == matches_debunked_claim.

The `dev` split was used to choose the validation model and thresholds. Only `test` numbers are
an honest estimate, and the set is small and hand-written (see the Wilson intervals).

Out: results/trust_eval_<tag>.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

from fakenews.config import RESULTS
from fakenews.service.pipeline import Verifier

CASES = Path(__file__).with_name("trust_eval_cases.tsv")


def load_cases(split: str = "all") -> list[dict]:
    with CASES.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    return [r for r in rows if split in ("all", r["split"])]


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3)]


def summarise(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["expect"] == "flag"]
    neg = [r for r in rows if r["expect"] == "no_flag"]
    tp = sum(r["flagged"] for r in pos)
    fp = sum(r["flagged"] for r in neg)
    out = {
        "n": len(rows), "n_should_flag": len(pos), "n_should_not_flag": len(neg),
        "true_flags": tp, "false_flags": fp,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "precision_ci95": wilson(tp, tp + fp),
        "recall": round(tp / len(pos), 3) if pos else None,
        "recall_ci95": wilson(tp, len(pos)),
        "false_flag_rate": round(fp / len(neg), 3) if neg else None,
        "false_flag_rate_ci95": wilson(fp, len(neg)),
        "accuracy": round((tp + len(neg) - fp) / len(rows), 3) if rows else None,
    }
    return out


def run(split: str, verifier: Verifier) -> dict:
    rows, t0 = [], time.time()
    for c in load_cases(split):
        res = verifier.verify(c["text"])
        rows.append({**c, "assessment": res.assessment,
                     "flagged": res.assessment == "matches_debunked_claim"})
    report = {"seconds_per_case": round((time.time() - t0) / len(rows), 2)}
    for s in sorted({r["split"] for r in rows}):
        part = [r for r in rows if r["split"] == s]
        report[s] = {"overall": summarise(part)}
        for key in ("lang", "category"):
            report[s][f"by_{key}"] = {
                v: summarise([r for r in part if r[key] == v])
                for v in sorted({r[key] for r in part})
            }
    report["cases"] = rows
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    args = ap.parse_args()
    verifier = Verifier()
    report = run(args.split, verifier)
    out = RESULTS / f"trust_eval_{args.tag}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    for s in ("dev", "test"):
        if s in report:
            o = report[s]["overall"]
            print(f"{s}: precision={o['precision']} recall={o['recall']} "
                  f"false_flag_rate={o['false_flag_rate']} accuracy={o['accuracy']} n={o['n']}")
    print(f"{report['seconds_per_case']}s per case -> {out}")


if __name__ == "__main__":
    main()
