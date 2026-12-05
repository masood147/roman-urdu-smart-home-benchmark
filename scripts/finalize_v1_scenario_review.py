"""Finalize a genuinely completed human review of the Phase 2 scenario candidate."""

from __future__ import annotations

from collections import Counter
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_v1_scenario_bank_candidate import FIELDS, POLICY, TARGETS


REVIEW_FIELDS = FIELDS + ["review_decision", "review_notes"]
DATE = re.compile(r"^20\d{2}-\d{2}-\d{2}$")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(review_path: Path, attestation_path: Path, output_path: Path, manifest_path: Path) -> dict:
    with review_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != REVIEW_FIELDS:
            raise ValueError("Review CSV columns do not match the scenario-review schema")
        rows = list(reader)
    if len(rows) != 500:
        raise ValueError(f"Review must contain exactly 500 rows; found {len(rows)}")
    decisions = Counter(row["review_decision"] for row in rows)
    invalid = set(decisions) - {"approve", "reject", "pending"}
    if invalid:
        raise ValueError(f"Invalid review decisions: {sorted(invalid)}")
    if decisions["pending"]:
        raise ValueError(f"Review is incomplete: {decisions['pending']} decisions remain pending")
    if decisions["reject"]:
        raise ValueError(f"Review contains {decisions['reject']} rejected scenarios; repair/regenerate before finalization")
    if decisions["approve"] != 500:
        raise ValueError("All 500 scenarios must be explicitly approved")
    for field in ("scenario_id", "semantic_group_id", "exact_semantic_meaning"):
        if len({row[field] for row in rows}) != 500:
            raise ValueError(f"Reviewed {field} values are not unique")
    counts = Counter(row["validity_target"] for row in rows)
    if counts != Counter(TARGETS):
        raise ValueError(f"Reviewed category counts changed: {dict(counts)}")

    attestation = json.loads(attestation_path.read_text(encoding="utf-8"))
    required = attestation.get("required_attestation_text", "")
    for field in ("reviewer_name", "reviewer_role", "review_date", "attestation"):
        if not str(attestation.get(field, "")).strip():
            raise ValueError(f"Attestation field {field} is required")
    if attestation.get("status") != "complete" or attestation.get("decision") != "approved":
        raise ValueError("Attestation status/decision is not complete and approved")
    if attestation.get("attestation") != required or not required:
        raise ValueError("Required attestation text was not affirmed exactly")
    if not DATE.fullmatch(attestation["review_date"]):
        raise ValueError("review_date must use YYYY-MM-DD")

    approved = []
    for row in rows:
        approved_row = {field: row[field] for field in FIELDS}
        approved_row["review_status"] = "human_approved"
        approved.append(approved_row)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(approved)
    manifest = {
        "status": "human_review_complete_candidate_not_recruitment_approved",
        "scenario_count": 500,
        "category_counts": dict(counts),
        "reviewer_name": attestation["reviewer_name"],
        "reviewer_role": attestation["reviewer_role"],
        "review_date": attestation["review_date"],
        "review_sha256": digest(review_path),
        "attestation_sha256": digest(attestation_path),
        "simulator_policy_sha256": digest(POLICY),
        "approved_bank_sha256": digest(output_path),
        "recruitment_authorized": False,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_csv", type=Path)
    parser.add_argument("attestation_json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = finalize(args.review_csv, args.attestation_json, args.output, args.manifest)
    except (ValueError, json.JSONDecodeError) as error:
        print(error)
        return 1
    print(f"Finalized {result['scenario_count']} human-reviewed scenarios; recruitment remains unauthorized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
