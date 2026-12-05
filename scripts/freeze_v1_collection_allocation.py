"""Regenerate and freeze the collection allocation from a human-approved scenario bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_v1_collection_allocation_draft import build


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(approved_bank: Path, approved_manifest: Path, output: Path) -> dict:
    if not approved_bank.is_file() or not approved_manifest.is_file():
        raise FileNotFoundError("Human-approved scenario bank and manifest are both required")
    review = json.loads(approved_manifest.read_text(encoding="utf-8"))
    if review.get("status") != "human_review_complete_candidate_not_recruitment_approved":
        raise ValueError("Scenario review manifest is not complete")
    if review.get("approved_bank_sha256") != digest(approved_bank):
        raise ValueError("Approved scenario-bank hash does not match review manifest")
    allocation = build(
        scenarios_path=approved_bank,
        output_path=output,
        required_review_status="human_approved",
        manifest_status="frozen_pending_recruitment_authorization",
    )
    allocation["approved_scenario_manifest_sha256"] = digest(approved_manifest)
    allocation["regeneration_required_if_inputs_change"] = True
    output.write_text(json.dumps(allocation, indent=2) + "\n", encoding="utf-8")
    return allocation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("approved_bank", type=Path)
    parser.add_argument("approved_manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = freeze(args.approved_bank, args.approved_manifest, args.output)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        print(f"Allocation freeze refused: {error}")
        return 1
    print(f"Frozen allocation created for {len(result['groups'])} groups; recruitment authorization remains pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
