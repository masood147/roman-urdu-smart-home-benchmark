"""Create a reproducible freeze manifest for inactive v0.4 without test inference."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.candidate_v04_validation import validate_candidate_v04


OUTPUT = ROOT / "data" / "versions" / "freeze_manifest_v0_4_candidate.json"
ARTIFACTS = [
    "data/versions/pilot_commands_v0_4_candidate.csv",
    "data/versions/dataset_profile_v0_4_candidate.json",
    "data/versions/split_manifest_v0_4_candidate.json",
    "data/versions/dataset_schema_v0_3_candidate.json",
    "data/versions/annotation_guidelines_v0_3_candidate.md",
    "data/versions/location_lexicon_v0_3_candidate.json",
    "config/versions/virtual_home_v0_2_candidate.json",
    "config/experiment_config_v0_4_candidate_development.json",
    "data/normalization_rules.md",
    "src/command_processor.py",
    "src/normalizer.py",
    "src/validator.py",
    "src/simulator.py",
    "src/experiment_runner.py",
    "src/evaluation.py",
    "src/error_analysis.py",
    "research/experimental_protocol.md",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    errors = validate_candidate_v04()
    if errors:
        raise SystemExit("v0.4 validation failed; freeze refused:\n- " + "\n- ".join(errors))

    dataset = ROOT / ARTIFACTS[0]
    with dataset.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    test_rows = [row for row in rows if row["split"] == "test"]

    files = {}
    for relative in ARTIFACTS:
        path = ROOT / relative
        if not path.is_file():
            raise SystemExit(f"Required freeze artifact missing: {relative}")
        files[relative] = {"sha256": sha256(path), "bytes": path.stat().st_size}

    manifest = {
        "freeze_id": "pilot-v0.4.0-candidate-freeze-1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_inactive_candidate",
        "dataset_version": "pilot-0.4.0-candidate",
        "row_count": len(rows),
        "group_count": len({row["variation_group_id"] for row in rows}),
        "test_row_count": len(test_rows),
        "test_group_count": len({row["variation_group_id"] for row in test_rows}),
        "held_out_test_processed": False,
        "candidate_activation_authorized": False,
        "final_experiment_authorized": False,
        "validation_gate_passed": True,
        "static_proposal_leakage_gate_passed": True,
        "development_run": {
            "split": "validation",
            "command_count": 44,
            "path": "results/development/v0_4_candidate_validation_after_interpreter_fix/run_manifest.json",
        },
        "files": files,
    }
    development_manifest = ROOT / manifest["development_run"]["path"]
    manifest["development_run"]["sha256"] = sha256(development_manifest)
    OUTPUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Created {OUTPUT.name}: {manifest['row_count']} rows, {manifest['group_count']} groups; "
        f"test rows={manifest['test_row_count']}; activation=false; final_authorization=false"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
