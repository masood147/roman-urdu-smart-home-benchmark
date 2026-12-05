"""Validate Phase 2 institutional authorization without activating recruitment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


DATE = re.compile(r"^20\d{2}-\d{2}-\d{2}$")
SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
REQUIRED_TEXT = [
    "institution", "department", "supervisor_name", "supervisor_official_contact", "approval_body",
    "approval_reference_or_exemption", "approval_date", "approved_participant_age_criteria",
    "approved_compensation", "approved_storage_location", "approved_retention_period",
    "withdrawal_deadline_and_procedure", "scenario_bank_manifest_sha256", "frozen_allocation_sha256",
    "authorization_statement", "required_authorization_statement",
]


def validate(path: Path, scenario_manifest: Path, frozen_allocation: Path) -> list[str]:
    record = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    if record.get("status") != "approved":
        errors.append("Recruitment authorization status is not approved")
    for field in REQUIRED_TEXT:
        if not str(record.get(field, "")).strip():
            errors.append(f"Required authorization field is blank: {field}")
    if not record.get("approved_recruitment_channels"):
        errors.append("At least one approved recruitment channel is required")
    if record.get("authorization_statement") != record.get("required_authorization_statement"):
        errors.append("Required recruitment authorization statement was not affirmed exactly")
    if record.get("approval_date") and not DATE.fullmatch(record["approval_date"]):
        errors.append("approval_date must use YYYY-MM-DD")
    if record.get("approval_expiry") and not DATE.fullmatch(record["approval_expiry"]):
        errors.append("approval_expiry must be blank or YYYY-MM-DD")
    for field in ("scenario_bank_manifest_sha256", "frozen_allocation_sha256"):
        if record.get(field) and not SHA256.fullmatch(record[field]):
            errors.append(f"{field} is not a SHA-256 value")
    if not scenario_manifest.is_file():
        errors.append("Human-approved scenario-bank manifest does not exist")
    else:
        scenario = json.loads(scenario_manifest.read_text(encoding="utf-8"))
        if scenario.get("status") != "human_review_complete_candidate_not_recruitment_approved":
            errors.append("Scenario-bank human review is not complete")
        if record.get("scenario_bank_manifest_sha256") != hashlib.sha256(scenario_manifest.read_bytes()).hexdigest():
            errors.append("Recorded scenario-bank manifest hash does not match the supplied file")
    if not frozen_allocation.is_file():
        errors.append("Frozen post-review allocation does not exist")
    else:
        allocation = json.loads(frozen_allocation.read_text(encoding="utf-8"))
        if allocation.get("status") != "frozen_pending_recruitment_authorization":
            errors.append("Collection allocation is not frozen for authorization")
        if record.get("frozen_allocation_sha256") != hashlib.sha256(frozen_allocation.read_bytes()).hexdigest():
            errors.append("Recorded frozen-allocation hash does not match the supplied file")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authorization", type=Path)
    parser.add_argument("--scenario-manifest", type=Path, required=True)
    parser.add_argument("--frozen-allocation", type=Path, required=True)
    args = parser.parse_args()
    errors = validate(args.authorization, args.scenario_manifest, args.frozen_allocation)
    if errors:
        print(f"Recruitment authorization validation failed with {len(errors)} error(s):")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Recruitment authorization record is complete; activation still requires a separate recorded action.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
