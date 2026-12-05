"""Audit whether Phase 2 is ready for leakage-safe participant recruitment."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "config" / "phase2_collection_allocation_policy.json"
SCENARIOS = ROOT / "data" / "v1_0" / "scenario_bank.csv"
CANDIDATE_MANIFEST = ROOT / "data" / "v1_0" / "scenario_bank_500_candidate_manifest.json"
CONSENT = ROOT / "research" / "phase2_participant_information_and_consent.md"


def audit() -> dict:
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    with SCENARIOS.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    scenario_ids = [row["scenario_id"] for row in rows]
    participant_scenarios = [row for row in rows if row["collection_source"] == "participant"]
    synthetic_scenarios = [row for row in rows if row["collection_source"] == "synthetic_safety_control"]
    consent = CONSENT.read_text(encoding="utf-8").casefold()
    candidate = json.loads(CANDIDATE_MANIFEST.read_text(encoding="utf-8")) if CANDIDATE_MANIFEST.exists() else None
    blockers = []
    target_groups = policy["targets"]["semantic_groups_min"]
    if len(set(scenario_ids)) != len(scenario_ids):
        blockers.append("Scenario IDs are not unique.")
    if len(rows) < target_groups:
        blockers.append(f"Only {len(rows)} scenarios exist; at least {target_groups} independent semantic groups are required.")
    if "[institution" in consent or "[supervisor" in consent or "do not recruit participants" in consent:
        blockers.append("Institutional/supervisor consent details and recruitment approval are incomplete.")
    if policy["status"] != "active_frozen":
        blockers.append("Collection allocation policy is not active and frozen.")
    return {
        "ready_for_recruitment": not blockers,
        "scenario_counts": {
            "total": len(rows),
            "participant": len(participant_scenarios),
            "synthetic_safety_control": len(synthetic_scenarios),
            "required_semantic_groups": target_groups,
            "shortfall": max(0, target_groups - len(rows)),
            "proposed_candidate": candidate["scenario_count"] if candidate else 0,
        },
        "candidate_status": candidate["status"] if candidate else "absent",
        "blockers": blockers,
        "required_split_design": "Preassign disjoint participant and semantic-group cohorts before collection.",
    }


def main() -> int:
    result = audit()
    print(json.dumps(result, indent=2))
    return 0 if result["ready_for_recruitment"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
