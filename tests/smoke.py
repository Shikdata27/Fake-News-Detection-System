"""Smoke test of a running API with the real models. Not collected by pytest.

    ./run.sh                              # in one terminal
    .venv/bin/python tests/smoke.py       # in another; add --link URL to test a real article

It checks behaviour, not accuracy. It reads the local fact-check index to pick real claims.
"""
from __future__ import annotations

import argparse
import sys

import requests

from fakenews.retrieval.index import INDEX_DIR

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def tiny_pdf(line: str) -> bytes:
    """A one-page PDF with selectable ASCII text."""
    stream = f"BT /F1 12 Tf 20 700 Td ({line}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("ascii")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--link", help="a public news article to test URL checking")
    args = ap.parse_args()

    import pandas as pd

    def post(**body):
        return requests.post(f"{args.api}/v1/verify", json=body, timeout=180)

    try:
        health = requests.get(f"{args.api}/health", timeout=30).json()
    except requests.RequestException:
        sys.exit(f"No API at {args.api}. Start it with ./run.sh")
    check("health is ok", health["status"] == "ok", health["status"])

    meta = pd.read_parquet(INDEX_DIR / "meta.parquet")
    claims = meta[(meta.lang == "en") & (meta.verdict == "false") & meta.claim.str.len().between(40, 120)
                  & meta.claim.str.isascii()].claim.sample(10, random_state=7).tolist()
    results = [(c, post(text=c).json()) for c in claims]
    rated = [(c, r) for c, r in results if r["verdict"] == "rated_false"]
    check("claims pasted word for word get a verdict", len(rated) >= 5, f"{len(rated)}/10 rated false")
    if rated:
        denied = post(text="It is not true that " + rated[0][0].rstrip(".") + ".").json()
        check("a denial of a rated claim gets no verdict", denied["verdict"] == "none", denied["reason"])

    other = post(text="My neighbour painted their garden fence green on Tuesday afternoon.").json()
    check("an unrelated sentence gets no verdict", other["verdict"] == "none", other["reason"])

    pdf = requests.post(f"{args.api}/v1/verify/pdf", timeout=180,
                        files={"file": ("claim.pdf", tiny_pdf("The city library opens at nine on weekdays."),
                                        "application/pdf")})
    check("a PDF is read and checked", pdf.status_code == 200, f"HTTP {pdf.status_code}")

    blocked = post(url="http://127.0.0.1:8000/health")
    check("a private address is refused", blocked.json().get("error", {}).get("code") == "url_not_allowed",
          f"HTTP {blocked.status_code}")
    empty = post()
    check("an empty request is rejected", empty.status_code == 422, f"HTTP {empty.status_code}")

    if args.link:
        linked = post(url=args.link)
        body = linked.json()
        check("the article link is read and checked", linked.status_code == 200,
              body.get("verdict") or body.get("error", {}).get("code", ""))

    print(f"\n{failures} failed" if failures else "\nAll checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
