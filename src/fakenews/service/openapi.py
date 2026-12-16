"""Write the API's OpenAPI document (no models or index needed).

    python -m fakenews.service.openapi            # -> docs/openapi.json
    npx openapi-typescript docs/openapi.json -o api-types.ts
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fakenews.config import ROOT
from fakenews.service.api import create_app

DEFAULT = ROOT / "docs" / "openapi.json"


def document() -> dict:
    return create_app(cors_origins=[]).openapi()


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    out.write_text(json.dumps(document(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                   newline="\n")
    print("written", out)


if __name__ == "__main__":
    main()
