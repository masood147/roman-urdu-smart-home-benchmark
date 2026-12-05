"""Create a recruitment activation record after all Phase 2 approval gates pass."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_v1_recruitment_authorization import validate


ACTIVATION_STATEMENT = "I authorize recruitment for the frozen Phase 2 materials recorded in this activation."
DATE = re.compile(r"^20\d{2}-\d{2}-\d{2}$")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def activate(
    authorization: Path,
    scenario_manifest: Path,
    frozen_allocation: Path,
    output: Path,
    activated_by: str,
    activation_date: str,
    statement: str,
) -> dict:
    errors = validate(authorization, scenario_manifest, frozen_allocation)
    if errors:
        raise ValueError("Recruitment authorization is invalid: " + "; ".join(errors))
    if not activated_by.strip():
        raise ValueError("A real activating researcher/supervisor name is required")
    if not DATE.fullmatch(activation_date):
        raise ValueError("activation_date must use YYYY-MM-DD")
    if statement != ACTIVATION_STATEMENT:
        raise ValueError("Required recruitment activation statement was not supplied exactly")
    if output.exists():
        raise FileExistsError("Recruitment activation record already exists; overwrite is prohibited")
    record = {
        "status": "recruitment_active",
        "activated_by": activated_by.strip(),
        "activation_date": activation_date,
        "activation_statement": statement,
        "authorization_sha256": digest(authorization),
        "scenario_manifest_sha256": digest(scenario_manifest),
        "frozen_allocation_sha256": digest(frozen_allocation),
        "participant_slots_are_unfilled_until_real_consent": True,
        "model_training_authorized": False,
        "protected_test_access_authorized": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authorization", type=Path)
    parser.add_argument("--scenario-manifest", type=Path, required=True)
    parser.add_argument("--frozen-allocation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--activated-by", required=True)
    parser.add_argument("--activation-date", required=True)
    parser.add_argument("--statement", required=True)
    args = parser.parse_args()
    try:
        record = activate(args.authorization, args.scenario_manifest, args.frozen_allocation, args.output, args.activated_by, args.activation_date, args.statement)
    except (ValueError, FileNotFoundError, FileExistsError, json.JSONDecodeError) as error:
        print(f"Recruitment activation refused: {error}")
        return 1
    print(f"Recruitment activated by {record['activated_by']} for frozen approved materials; participant slots remain unfilled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
