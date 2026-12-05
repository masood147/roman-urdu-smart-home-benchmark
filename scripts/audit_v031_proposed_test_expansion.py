"""Statically audit the proposed v0.3.1 test expansion without processing commands."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.leakage_audit import audit_records


CANDIDATE = ROOT / "data" / "versions" / "pilot_commands_v0_3_candidate.csv"
MANIFEST = ROOT / "research" / "proposed_v0_3_1_test_group_manifest.csv"
OUTPUT = ROOT / "research" / "proposed_v0_3_1_static_leakage_audit.json"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    existing = read(CANDIDATE)
    for row in existing:
        row["lineage_key"] = row["variation_group_id"]

    proposed = []
    for group in read(MANIFEST):
        for number in (1, 2, 3):
            proposed.append(
                {
                    "command_text": group[f"command_{number}"],
                    "variation_group_id": group["variation_group_id"],
                    "lineage_key": group["variation_group_id"],
                    "split": group["split"],
                    "device": group["device"],
                    "location": group["location"],
                    "device_id": group["device_id"],
                    "action": group["action"],
                    "parameter_name": group["parameter_name"],
                    "parameter_value": group["parameter_value"],
                    "validity": group["validity"],
                }
            )

    combined = [*existing, *proposed]
    report = audit_records(combined)

    exact_groups: dict[str, set[str]] = defaultdict(set)
    for row in combined:
        exact_groups[row["command_text"].strip().casefold()].add(row["variation_group_id"])
    cross_group_exact_duplicates = [
        {"command_text": text, "groups": sorted(groups)}
        for text, groups in exact_groups.items()
        if text and len(groups) > 1
    ]

    proposed_signatures = defaultdict(list)
    for row in proposed:
        signature = "|".join(
            row[field].casefold()
            for field in ("device", "location", "device_id", "action", "parameter_name", "parameter_value", "validity")
        )
        proposed_signatures[signature].append(row["variation_group_id"])

    report["proposal_row_count"] = len(proposed)
    report["proposal_group_count"] = len({row["variation_group_id"] for row in proposed})
    report["cross_group_exact_duplicates"] = cross_group_exact_duplicates
    report["proposal_semantic_signature_duplicates"] = [
        {"signature": signature, "groups": sorted(set(groups))}
        for signature, groups in proposed_signatures.items()
        if len(set(groups)) > 1 and not signature.endswith("|malformed")
    ]
    report["passes_proposal_gate"] = (
        report["passes_hard_leakage_gate"]
        and not cross_group_exact_duplicates
        and not report["proposal_semantic_signature_duplicates"]
    )
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Statically audited {len(proposed)} proposed commands in {report['proposal_group_count']} groups; "
        f"proposal_gate={report['passes_proposal_gate']}; findings={report['severity_counts']}"
    )
    return 0 if report["passes_proposal_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
