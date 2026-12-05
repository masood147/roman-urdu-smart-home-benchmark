"""Compare a completed proposed-v0.3.1 blind review with frozen design metadata."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from compare_v03_annotation_review import MAPPINGS, read


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research" / "proposed_v0_3_1_test_group_manifest.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def frozen_gold() -> dict[str, dict[str, str]]:
    gold: dict[str, dict[str, str]] = {}
    sequence = 1
    for group in read_csv(MANIFEST):
        for number in (1, 2, 3):
            proposal_id = f"proposed_cmd_{sequence:03d}"
            gold[proposal_id] = {
                "command_text": group[f"command_{number}"],
                "validity": group["validity"],
                "canonical_intent": "invalid",
                "device": group["device"],
                "location": group["location"],
                "device_id": group["device_id"],
                "action": group["action"],
                "parameter_name": group["parameter_name"],
                "parameter_value": group["parameter_value"],
                "expected_response": group["expected_response"],
            }
            sequence += 1
    return gold


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reviews = read(args.review)
    gold = frozen_gold()
    identifiers = [row.get("proposal_command_id", "") for row in reviews]
    if len(reviews) != len(gold) or len(set(identifiers)) != len(gold) or set(identifiers) != set(gold):
        raise ValueError("Review must contain every proposed command exactly once")
    if any(row.get("reviewer_decision") == "pending" for row in reviews):
        raise ValueError("Review is incomplete: pending decisions remain")
    if any(not row.get("reviewer_name", "").strip() for row in reviews):
        raise ValueError("Every reviewed row must identify the real reviewer")

    disagreements = []
    for review in reviews:
        identifier = review["proposal_command_id"]
        expected = gold[identifier]
        fields = [
            review_field
            for review_field, gold_field in MAPPINGS
            if review.get(review_field, "").strip() != expected.get(gold_field, "").strip()
        ]
        if fields or review.get("reviewer_decision") != "agree_independently":
            disagreements.append(
                {
                    "proposal_command_id": identifier,
                    "command_text": review["command_text"],
                    "reviewer_name": review["reviewer_name"],
                    "reviewer_decision": review["reviewer_decision"],
                    "disagreement_fields": "|".join(fields),
                    "adjudication_status": "pending",
                    "adjudication_notes": "",
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "proposal_command_id", "command_text", "reviewer_name", "reviewer_decision",
        "disagreement_fields", "adjudication_status", "adjudication_notes",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(disagreements)
    print(f"Compared {len(reviews)} proposed-command reviews; {len(disagreements)} require adjudication")
    print("No inter-annotator agreement statistic was computed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
