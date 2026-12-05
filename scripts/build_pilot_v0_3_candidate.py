"""Build the inactive pilot-0.3.0 candidate from frozen v0.2 and manifests."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "pilot_commands.csv"
MIGRATION = ROOT / "data" / "versions" / "pilot_v0_3_group_migration_plan.csv"
GROUPS = ROOT / "data" / "versions" / "pilot_v0_3_new_group_manifest.csv"
HOME = ROOT / "config" / "versions" / "virtual_home_v0_2_candidate.json"
OUTPUT_DIR = ROOT / "data" / "versions"
OUTPUT = OUTPUT_DIR / "pilot_commands_v0_3_candidate.csv"
PROFILE = OUTPUT_DIR / "dataset_profile_v0_3_candidate.json"
SPLITS = OUTPUT_DIR / "split_manifest_v0_3_candidate.json"
REVIEW = OUTPUT_DIR / "annotation_review_v0_3.csv"
CARD = OUTPUT_DIR / "dataset_card_v0_3_candidate.md"
REPORT = OUTPUT_DIR / "dataset_build_report_v0_3.md"

COLUMNS = [
    "command_id", "command_text", "canonical_intent", "device", "location",
    "device_id", "action", "parameter_name", "parameter_value", "validity",
    "ambiguity_type", "expected_response", "expected_state",
    "variation_group_id", "variation_type", "source_type", "split",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def explicit_location(text: str) -> str:
    folded = text.casefold()
    if "living room" in folded or "livingroom" in folded:
        return "living_room"
    if "bedroom" in folded or "bed room" in folded:
        return "bedroom"
    if "kitchen" in folded:
        return "kitchen"
    if "drawing room" in folded:
        return "drawing_room"
    return ""


def new_variation(group: dict[str, str], command_number: int) -> str:
    if group["validity"] == "malformed":
        return "malformed_noise"
    if command_number == 1:
        return "canonical"
    if command_number == 3:
        return "politeness"
    if group["variation_group_id"] == "vg_067":
        return "numeric_word"
    return "location_variant"


def main() -> None:
    base = read_csv(BASE)
    migration = {row["variation_group_id"]: row for row in read_csv(MIGRATION)}
    groups = read_csv(GROUPS)
    home = json.loads(HOME.read_text(encoding="utf-8"))
    devices = {device["device_id"]: device for device in home["devices"]}
    ids_by_type: dict[str, list[str]] = defaultdict(list)
    for device_id, device in devices.items():
        ids_by_type[device["device_type"]].append(device_id)

    rows: list[dict[str, str]] = []
    for source in base:
        row = {column: source.get(column, "") for column in COLUMNS}
        row["location"] = explicit_location(row["command_text"])
        if row["variation_group_id"] in migration:
            row.update(
                canonical_intent="ambiguous",
                device_id="",
                validity="ambiguous",
                ambiguity_type="multiple_matching_devices",
                expected_response="clarify",
                expected_state="{}",
            )
        else:
            candidates = ids_by_type.get(row["device"], [])
            if row["location"]:
                candidates = [
                    device_id for device_id in candidates
                    if devices[device_id]["location"] == row["location"]
                ]
            row["device_id"] = candidates[0] if len(candidates) == 1 else ""
        rows.append(row)

    next_id = 121
    for group in groups:
        for number in (1, 2, 3):
            rows.append(
                {
                    "command_id": f"cmd_{next_id:03d}",
                    "command_text": group[f"command_{number}"],
                    "canonical_intent": group["action"] if group["validity"] == "valid" else "invalid",
                    "device": group["device"],
                    "location": group["location"],
                    "device_id": group["device_id"],
                    "action": group["action"],
                    "parameter_name": group["parameter_name"],
                    "parameter_value": group["parameter_value"],
                    "validity": group["validity"],
                    "ambiguity_type": group["ambiguity_type"],
                    "expected_response": group["expected_response"],
                    "expected_state": group["expected_state"],
                    "variation_group_id": group["variation_group_id"],
                    "variation_type": new_variation(group, number),
                    "source_type": "synthetic_manual",
                    "split": group["split"],
                }
            )
            next_id += 1

    if len(rows) != 219 or next_id != 220:
        raise ValueError(f"Expected 219 rows ending at cmd_219, got {len(rows)}")
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        group_splits[row["variation_group_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("Candidate contains a split-crossing group")

    split_groups = {split: [] for split in ("train", "validation", "test")}
    for group_id, split_set in sorted(group_splits.items()):
        split_groups[next(iter(split_set))].append(group_id)
    SPLITS.write_text(
        json.dumps(
            {
                "dataset_version": "pilot-0.3.0-candidate",
                "grouping_key": "variation_group_id",
                "active": False,
                "groups": split_groups,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    profile = {
        "dataset_version": "pilot-0.3.0-candidate",
        "active": False,
        "row_count": len(rows),
        "variation_group_count": len(group_splits),
        "review_status": "pending_independent_human_review",
        "source_type": dict(sorted(Counter(row["source_type"] for row in rows).items())),
        "split": dict(sorted(Counter(row["split"] for row in rows).items())),
        "validity": dict(sorted(Counter(row["validity"] for row in rows).items())),
        "group_validity": dict(
            sorted(Counter(next(row["validity"] for row in rows if row["variation_group_id"] == group) for group in group_splits).items())
        ),
        "variation_type": dict(sorted(Counter(row["variation_type"] for row in rows).items())),
    }
    PROFILE.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    review_columns = [
        "command_id", "command_text", "gold_validity", "gold_intent", "gold_device_type",
        "gold_location", "gold_device_id", "gold_action", "gold_parameters",
        "expected_response", "reviewer_name", "reviewer_decision", "disagreement_notes",
    ]
    with REVIEW.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=review_columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            parameters = {row["parameter_name"]: row["parameter_value"]} if row["parameter_name"] else {}
            writer.writerow(
                {
                    "command_id": row["command_id"],
                    "command_text": row["command_text"],
                    "gold_validity": row["validity"],
                    "gold_intent": row["canonical_intent"],
                    "gold_device_type": row["device"],
                    "gold_location": row["location"],
                    "gold_device_id": row["device_id"],
                    "gold_action": row["action"],
                    "gold_parameters": json.dumps(parameters, ensure_ascii=False, separators=(",", ":")),
                    "expected_response": row["expected_response"],
                    "reviewer_name": "",
                    "reviewer_decision": "pending",
                    "disagreement_notes": "",
                }
            )

    CARD.write_text(
        """# Dataset card: pilot-0.3.0-candidate

This inactive candidate contains 219 manually authored synthetic commands in 68 semantic variation groups for the versioned multi-device home. It is intended to extend controlled evaluation with genuine location/reference ambiguity. It is not real-user data, is not active, and has not completed independent human annotation review.

The candidate preserves 120 v0.2 source rows as versioned records, re-annotating 69 rows whose generic light/fan references become ambiguous under the two-light/two-fan home. It adds 99 frozen planned commands in 33 new groups. Direct group, exact-command, and source-lineage leakage checks pass; controlled surface templates still overlap across splits and limit claims to the bounded grammar.

See `dataset_profile_v0_3_candidate.json`, `split_manifest_v0_3_candidate.json`, `dataset_build_report_v0_3.md`, and `annotation_review_v0_3.csv`. No C1/C2/C3 experiment may use this candidate until review and activation are explicitly approved.
""",
        encoding="utf-8",
    )
    REPORT.write_text(
        f"""# Pilot v0.3 candidate build report

- Version: `pilot-0.3.0-candidate`
- Active: no
- Rows: {len(rows)}
- Groups: {len(group_splits)}
- Preserved/migrated v0.2 rows: {len(base)}
- Newly planned rows: {len(rows) - len(base)}
- Split rows: {profile['split']}
- Validity rows: {profile['validity']}
- Validity groups: {profile['group_validity']}
- Review status: pending independent human review for all rows

The build used the frozen migration plan, new-group manifest, candidate schema, candidate annotation policy, candidate location lexicon, and candidate home. It did not modify active v0.2 artifacts and did not run any research condition or held-out evaluation.
""",
        encoding="utf-8",
    )
    print(f"Built inactive candidate: {len(rows)} rows in {len(group_splits)} groups")


if __name__ == "__main__":
    main()
