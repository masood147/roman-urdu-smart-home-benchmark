"""Check manuscript DOI references against Crossref metadata."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts" / "build_ieee_access_manuscript_v3.py"


def main() -> int:
    text = SOURCE.read_text(encoding="utf-8")
    dois = [item.rstrip(".,") for item in re.findall(r"doi: ([^\" ]+)", text)]
    rows = []
    for doi in dois:
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
        request = urllib.request.Request(url, headers={"User-Agent": "roman-urdu-reference-audit/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                message = json.load(response)["message"]
            rows.append({
                "doi": doi,
                "status": "resolved",
                "title": (message.get("title") or [""])[0],
                "year": (message.get("published", {}).get("date-parts") or [[None]])[0][0],
                "type": message.get("type", ""),
            })
        except Exception as error:
            rows.append({"doi": doi, "status": "unresolved", "error": type(error).__name__})
    print(json.dumps({"doi_count": len(dois), "records": rows}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
