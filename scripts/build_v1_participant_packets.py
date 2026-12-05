"""Build label-blind participant collection packets after recruitment activation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


PACKET_FIELDS = ["item_number", "scenario_id", "scenario_prompt", "participant_command"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(activation_path: Path, allocation_path: Path, approved_bank: Path, output_dir: Path) -> dict:
    for path, label in ((activation_path, "activation"), (allocation_path, "frozen allocation"), (approved_bank, "approved scenario bank")):
        if not path.is_file():
            raise FileNotFoundError(f"Required {label} file does not exist")
    activation = json.loads(activation_path.read_text(encoding="utf-8"))
    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    if activation.get("status") != "recruitment_active":
        raise PermissionError("Recruitment is not active")
    if allocation.get("status") != "frozen_pending_recruitment_authorization":
        raise ValueError("Allocation is not the frozen authorized form")
    if activation.get("frozen_allocation_sha256") != digest(allocation_path):
        raise ValueError("Activation does not match the frozen allocation")
    if allocation.get("scenario_bank_sha256") != digest(approved_bank):
        raise ValueError("Frozen allocation does not match the approved scenario bank")

    with approved_bank.open(encoding="utf-8-sig", newline="") as handle:
        scenarios = {row["scenario_id"]: row for row in csv.DictReader(handle)}
    if len(scenarios) != 500 or any(row["review_status"] != "human_approved" for row in scenarios.values()):
        raise ValueError("Approved scenario bank is incomplete or not human-approved")

    output_dir.mkdir(parents=True, exist_ok=False)
    packet_records = []
    for slot in allocation["recruitment_slots"]:
        if slot["status"] != "unfilled_not_a_participant":
            raise ValueError(f"Slot {slot['recruitment_slot_id']} was unexpectedly filled")
        cohort_dir = output_dir / slot["cohort"]
        cohort_dir.mkdir(exist_ok=True)
        packet_path = cohort_dir / f"{slot['recruitment_slot_id']}.csv"
        with packet_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PACKET_FIELDS)
            writer.writeheader()
            for number, scenario_id in enumerate(slot["assigned_scenario_ids"], start=1):
                if scenario_id not in scenarios:
                    raise ValueError(f"Unknown scenario in allocation: {scenario_id}")
                writer.writerow({
                    "item_number": number, "scenario_id": scenario_id,
                    "scenario_prompt": scenarios[scenario_id]["scenario_text"], "participant_command": "",
                })
        packet_records.append({
            "recruitment_slot_id": slot["recruitment_slot_id"], "cohort": slot["cohort"],
            "file": str(packet_path), "sha256": digest(packet_path), "items": len(slot["assigned_scenario_ids"]),
        })
    manifest = {
        "status": "packets_ready_unassigned_pending_individual_consent",
        "activation_sha256": digest(activation_path),
        "frozen_allocation_sha256": digest(allocation_path),
        "approved_scenario_bank_sha256": digest(approved_bank),
        "packet_count": len(packet_records),
        "item_count": sum(item["items"] for item in packet_records),
        "gold_labels_included": False,
        "model_predictions_included": False,
        "participant_identifiers_included": False,
        "packets": packet_records,
    }
    (output_dir / "packet_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("activation", type=Path)
    parser.add_argument("frozen_allocation", type=Path)
    parser.add_argument("approved_scenario_bank", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = build(args.activation, args.frozen_allocation, args.approved_scenario_bank, args.output_dir)
    except (FileNotFoundError, FileExistsError, PermissionError, ValueError, json.JSONDecodeError) as error:
        print(f"Participant packet generation refused: {error}")
        return 1
    print(f"Created {result['packet_count']} label-blind unassigned packets with {result['item_count']} response items.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
