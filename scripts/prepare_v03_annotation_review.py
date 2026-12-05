"""Create a gold-blind human annotation template for the v0.3 candidate."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "versions" / "pilot_commands_v0_3_candidate.csv"
OUTPUT = ROOT / "data" / "versions" / "annotation_review_v0_3_blind.csv"

FIELDS = [
    "command_id", "command_text", "reviewer_name", "reviewer_validity",
    "reviewer_intent", "reviewer_device_type", "reviewer_location",
    "reviewer_device_id", "reviewer_action", "reviewer_parameter_name",
    "reviewer_parameter_value", "reviewer_expected_response",
    "reviewer_decision", "disagreement_notes",
]


def main() -> None:
    with SOURCE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "command_id": row["command_id"],
                    "command_text": row["command_text"],
                    "reviewer_name": "",
                    "reviewer_validity": "",
                    "reviewer_intent": "",
                    "reviewer_device_type": "",
                    "reviewer_location": "",
                    "reviewer_device_id": "",
                    "reviewer_action": "",
                    "reviewer_parameter_name": "",
                    "reviewer_parameter_value": "",
                    "reviewer_expected_response": "",
                    "reviewer_decision": "pending",
                    "disagreement_notes": "",
                }
            )
    print(f"Prepared blind review template for {len(rows)} commands: {OUTPUT}")


if __name__ == "__main__":
    main()

