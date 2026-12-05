"""Build a leakage-safe draft allocation of scenario groups and recruitment slots."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "data" / "v1_0" / "scenario_bank_500_candidate.csv"
POLICY = ROOT / "config" / "phase2_collection_allocation_policy.json"
OUTPUT = ROOT / "data" / "v1_0" / "collection_allocation_draft.json"
SEED = 2026
GROUP_TARGETS = {"train": 350, "validation": 75, "test": 75}
SLOT_TARGETS = {"train": 70, "validation": 15, "test": 15}
RESPONSES_PER_SLOT = 30


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stratified_groups(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    assignments = {split: [] for split in GROUP_TARGETS}
    cycle = ["train"] * 14 + ["validation"] * 3 + ["test"] * 3
    validity_counts = Counter(row["validity_target"] for row in rows)
    for validity in sorted(validity_counts):
        buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            if row["validity_target"] == validity:
                buckets[row["device_type"]].append(row)
        rng = random.Random(SEED + sum(ord(char) for char in validity))
        for bucket in buckets.values():
            rng.shuffle(bucket)
        ordered = []
        while any(buckets.values()):
            for device in sorted(buckets):
                if buckets[device]:
                    ordered.append(buckets[device].pop())
        category_targets = {
            "train": validity_counts[validity] * 70 // 100,
            "validation": validity_counts[validity] * 15 // 100,
        }
        category_targets["test"] = validity_counts[validity] - category_targets["train"] - category_targets["validation"]
        cursor = 0
        for row in ordered:
            for _ in range(len(cycle)):
                split = cycle[cursor % len(cycle)]
                cursor += 1
                current = sum(item["validity_target"] == validity for item in assignments[split])
                if current < category_targets[split]:
                    assignments[split].append(row)
                    break
    if {split: len(rows) for split, rows in assignments.items()} != GROUP_TARGETS:
        raise ValueError("Unable to meet group allocation targets")
    return assignments


def build(
    scenarios_path: Path = SCENARIOS,
    output_path: Path = OUTPUT,
    required_review_status: str = "pending_human_review",
    manifest_status: str = "draft_pending_scenario_review_and_recruitment_approval",
) -> dict:
    with scenarios_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 500 or any(row["review_status"] != required_review_status for row in rows):
        raise ValueError(f"Expected an intact 500-row bank with review_status={required_review_status}")
    groups = stratified_groups(rows)
    group_records = []
    participant_by_split = {}
    for split, split_rows in groups.items():
        for row in split_rows:
            group_records.append({
                "scenario_id": row["scenario_id"], "semantic_group_id": row["semantic_group_id"],
                "source_lineage": f"scenario_{row['scenario_id']}", "validity_target": row["validity_target"],
                "device_type": row["device_type"], "cohort": split,
            })
        participant_by_split[split] = [row["scenario_id"] for row in split_rows if row["collection_source"] == "participant"]

    slots = []
    slot_number = 1
    for split in ("train", "validation", "test"):
        available = participant_by_split[split]
        if len(available) < RESPONSES_PER_SLOT:
            raise ValueError(f"Insufficient participant scenarios in {split} cohort")
        rng = random.Random(SEED + {"train": 1, "validation": 2, "test": 3}[split])
        shuffled = list(available)
        rng.shuffle(shuffled)
        cursor = 0
        for _ in range(SLOT_TARGETS[split]):
            if cursor + RESPONSES_PER_SLOT > len(shuffled):
                rng.shuffle(shuffled)
                cursor = 0
            assigned = shuffled[cursor:cursor + RESPONSES_PER_SLOT]
            cursor += RESPONSES_PER_SLOT
            slots.append({
                "recruitment_slot_id": f"slot_{slot_number:03d}", "cohort": split,
                "status": "unfilled_not_a_participant", "assigned_scenario_ids": assigned,
            })
            slot_number += 1

    manifest = {
        "status": manifest_status,
        "seed": SEED,
        "scenario_bank_sha256": sha256(scenarios_path),
        "allocation_policy_sha256": sha256(POLICY),
        "group_targets": GROUP_TARGETS,
        "slot_targets": SLOT_TARGETS,
        "responses_per_slot": RESPONSES_PER_SLOT,
        "planned_participant_responses": sum(SLOT_TARGETS.values()) * RESPONSES_PER_SLOT,
        "wording_included": False,
        "groups": group_records,
        "recruitment_slots": slots,
        "activation_requirements": [
            "Complete human review of all proposed scenarios.",
            "Remove or repair rejected scenarios and regenerate this allocation.",
            "Complete institutional details and obtain recruitment approval.",
            "Freeze and hash the approved scenario bank, simulator policy, and allocation.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = build()
    print(f"Built draft for {len(result['groups'])} groups and {len(result['recruitment_slots'])} unfilled slots; status={result['status']}")
