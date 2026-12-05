"""Conservative automated privacy scan for the de-identified public CSV."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "outputs/public_release/Roman_Urdu_Human_Commands_v1_release_candidate/roman_urdu_human_commands_v1.csv"
OUT = CSV.parent / "AUTOMATED_PRIVACY_SCAN.json"

PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "url": re.compile(r"\b(?:https?://|www\.)\S+", re.I),
    "phone_like": re.compile(r"(?<!\d)(?:\+?92[- ]?)?0?3\d{2}[- ]?\d{7}(?!\d)"),
    "cnic_like": re.compile(r"(?<!\d)\d{5}[- ]?\d{7}[- ]?\d(?!\d)"),
    "name_disclosure_phrase": re.compile(r"\b(?:mera naam|my name is|naam hai)\b", re.I),
    "registration_phrase": re.compile(r"\b(?:registration|roll\s*(?:no|number)|student\s*id)\b", re.I),
}


def main():
    df = pd.read_csv(CSV, dtype=str, keep_default_na=False)
    findings = []
    for row in df.itertuples(index=False):
        text = row.raw_command_text
        for kind, pattern in PATTERNS.items():
            if pattern.search(text):
                findings.append({"command_id": row.command_id, "pattern": kind})
    report = {
        "file": str(CSV),
        "rows_scanned": len(df),
        "patterns": list(PATTERNS),
        "flagged_rows": len({f['command_id'] for f in findings}),
        "findings": findings,
        "interpretation": "Zero flags supports automated screening only; it does not replace a human privacy review before public deposit.",
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
