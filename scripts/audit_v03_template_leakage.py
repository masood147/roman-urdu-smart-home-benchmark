"""Audit static v0.3 planned text and metadata for cross-split leakage."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.leakage_audit import audit_records


def main() -> int:
    base = pd.read_csv(
        PROJECT_ROOT / "data" / "pilot_commands.csv", dtype=str, keep_default_na=False
    ).to_dict(orient="records")
    for row in base:
        row["lineage_key"] = row["variation_group_id"]

    manifest_path = PROJECT_ROOT / "data" / "versions" / "pilot_v0_3_new_group_manifest.csv"
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        groups = list(csv.DictReader(handle))
    planned = []
    for group in groups:
        for command_number in (1, 2, 3):
            planned.append(
                {
                    "command_text": group[f"command_{command_number}"],
                    "variation_group_id": group["variation_group_id"],
                    "lineage_key": group["source_group_id"] or group["variation_group_id"],
                    "split": group["split"],
                    "device": group["device"],
                    "action": group["action"],
                    "parameter_name": group["parameter_name"],
                    "validity": group["validity"],
                }
            )

    report = audit_records([*base, *planned])
    output = PROJECT_ROOT / "data" / "versions" / "pilot_v0_3_leakage_audit.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Audited {report['row_count']} planned rows in {report['group_count']} groups; "
        f"hard_gate={report['passes_hard_leakage_gate']}; findings={report['severity_counts']}"
    )
    return 0 if report["passes_hard_leakage_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

