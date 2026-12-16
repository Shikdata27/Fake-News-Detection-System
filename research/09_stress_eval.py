"""Stress tests for denials, rebuttals, long sentences, swapped subjects and questions.

    python research/09_stress_eval.py --label after [--sample]

These are CONSTRUCTED cases that probe known failure modes. The rates say nothing about how often
such inputs occur, or how the system performs on real traffic. The earlier evaluation
(08_trust_eval.py and results/trust_eval_*.json) is left untouched.

`--sample` additionally takes 100 random fact-checked claims per group from the index, and adds a
denial to each one that gets a verdict when pasted as it is.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

from fakenews.service.pipeline import Verifier

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "research" / "stress_cases.tsv"
VERDICTS = {"matches_debunked_claim", "matches_verified_true_claim", "mixed_evidence"}
OFFERED = {"same", "possible"}   # evidence presented as being (possibly) about the user's claim


def load_cases() -> list[dict]:
    rows = [ln for ln in CASES.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")]
    keys = rows[0].split("\t")
    cases = [dict(zip(keys, ln.split("\t"))) for ln in rows[1:]]
    for c in cases:
        c["text"] = c["text"].replace("\\n", "\n")
    return cases


def run_case(v: Verifier, case: dict) -> dict:
    res = v.verify(case["text"])
    offered = [e for e in res.evidence if e.stance in OFFERED]
    return {**case, "assessment": res.assessment, "reason": getattr(res, "reason", None),
            "gave_verdict": res.assessment in VERDICTS,
            "offered_any": bool(offered),
            "offered_right": case["match"] != "-" and any(case["match"] in e.claim for e in offered)}


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    groups = sorted({(r["expect"], r["category"], r["lang"]) for r in rows})
    for expect, cat, lang in groups:
        g = [r for r in rows if (r["expect"], r["category"], r["lang"]) == (expect, cat, lang)]
        if expect == "no_verdict":
            d = {"n": len(g), "false_positives": sum(r["gave_verdict"] for r in g),
                 "offered_as_possible_match": sum(r["offered_any"] and not r["gave_verdict"] for r in g)}
        else:
            d = {"n": len(g), "false_negatives": sum(not r["gave_verdict"] for r in g),
                 "right_factcheck_not_shown": sum(not r["offered_right"] for r in g)}
        out[f"{expect} | {cat} | {lang}"] = d
    return out


def index_sample(v: Verifier, n: int = 100, seed: int = 7) -> dict:
    meta = v.index.meta
    prefix = {"en": lambda c: "It is not true that " + c.rstrip(".") + ".",
              "hi": lambda c: "यह बात सच नहीं है कि " + c.rstrip("।.") + "।"}
    after = {"en": lambda c: c.rstrip(".") + ". This is false.",
             "hi": lambda c: c.rstrip("।.") + "। यह झूठ है।"}
    out = {}
    for verdict, lang in [("false", "en"), ("false", "hi"), ("true", "en")]:
        claims = [c.strip() for c in meta[(meta.lang == lang) & (meta.verdict == verdict)].claim
                  if 30 <= len(c.strip()) <= 160]
        random.Random(seed).shuffle(claims)
        tally: Counter = Counter(sampled=len(claims[:n]))
        for claim in claims[:n]:
            if v.verify(claim).assessment not in VERDICTS:
                continue
            tally["verdict_when_pasted_as_is"] += 1
            tally["still_verdict_with_not_true_prefix"] += v.verify(prefix[lang](claim)).assessment in VERDICTS
            tally["still_verdict_with_this_is_false_after"] += v.verify(after[lang](claim)).assessment in VERDICTS
        out[f"{verdict} | {lang}"] = dict(tally)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="name of the results file, e.g. before / after")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    v = Verifier()
    v.warmup()
    rows = [run_case(v, c) for c in load_cases()]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    scorer = v.scorer
    report = {
        "kind": "constructed stress tests - not a measure of real-world performance",
        "code": {"commit": commit, "uncommitted_changes_in_src": dirty},
        "model": {"nli": getattr(scorer, "model_name", None), "revision": getattr(scorer, "revision", None),
                  "index_size": int(len(v.index.meta))},
        "summary": summarise(rows),
        "index_sample": index_sample(v) if args.sample else None,
        "cases": rows,
    }
    out = ROOT / "results" / f"stress_eval_{args.label}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for key, d in report["summary"].items():
        print(f"{key:<48} {d}")
    for key, d in (report["index_sample"] or {}).items():
        print(f"sample {key:<10} {d}")
    print("written", out)


if __name__ == "__main__":
    main()
