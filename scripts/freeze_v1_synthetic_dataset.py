"""Freeze the validated synthetic v1.0 candidate and physically separate held-out test data."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_v1_dataset import validate_file


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "data" / "v1_0" / "synthetic_commands_v1_0_candidate.csv"
CANDIDATE_MANIFEST = ROOT / "data" / "v1_0" / "synthetic_commands_v1_0_candidate_manifest.json"
DEFAULT_OUTPUT = ROOT / "data" / "v1_0" / "frozen" / "synthetic_v1_0_freeze_2"
FREEZE_ID = "synthetic-v1.0-freeze-2"
HASHED_INPUTS = [
    ROOT / "scripts" / "build_v1_synthetic_dataset.py",
    ROOT / "data" / "v1_0" / "scenario_bank_500_candidate.csv",
    ROOT / "config" / "virtual_home_v1_0_candidate.json",
    ROOT / "data" / "v1_0" / "collection_allocation_draft.json",
    ROOT / "data" / "v1_0" / "collection_schema.json",
    ROOT / "config" / "model_benchmark_v1_0.json",
    ROOT / "requirements-phase2.txt",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(output_dir: Path = DEFAULT_OUTPUT) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Freeze directory already exists: {output_dir}")
    candidate_manifest = json.loads(CANDIDATE_MANIFEST.read_text(encoding="utf-8"))
    if candidate_manifest.get("status") != "synthetic_candidate_not_test_authorized":
        raise ValueError("Synthetic candidate manifest is not in the expected locked-candidate state")
    errors = validate_file(CANDIDATE, require_adjudicated=True)
    if errors:
        raise ValueError("Candidate validation failed: " + "; ".join(errors[:10]))
    with CANDIDATE.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    development = [row for row in rows if row["split"] in {"train", "validation"}]
    held_out = [row for row in rows if row["split"] == "test"]
    if len(development) != 2550 or len(held_out) != 450:
        raise ValueError("Unexpected development/test counts")
    dev_groups = {row["semantic_group_id"] for row in development}
    test_groups = {row["semantic_group_id"] for row in held_out}
    if dev_groups & test_groups:
        raise ValueError("Semantic-group leakage between development and held-out test")
    output_dir.mkdir(parents=True)
    development_path = output_dir / "development_commands.csv"
    test_path = output_dir / "held_out_test_commands.csv"
    for path, subset in ((development_path, development), (test_path, held_out)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(subset)
    manifest = {
        "freeze_id": FREEZE_ID,
        "status": "frozen_development_not_authorized",
        "source_claim": "researcher-authored controlled synthetic benchmark",
        "candidate_csv_sha256": digest(CANDIDATE),
        "candidate_manifest_sha256": digest(CANDIDATE_MANIFEST),
        "hashed_inputs": {str(path.relative_to(ROOT)): digest(path) for path in HASHED_INPUTS},
        "development": {
            "file": "development_commands.csv", "sha256": digest(development_path),
            "commands": len(development), "groups": len(dev_groups),
            "split_counts": {split: sum(row["split"] == split for row in development) for split in ("train", "validation")},
        },
        "held_out_test": {
            "file": "held_out_test_commands.csv", "sha256": digest(test_path),
            "commands": len(held_out), "groups": len(test_groups), "locked": True,
            "single_final_run_authorized": False,
        },
        "model_training_authorized": False,
        "post_test_tuning_prohibited": True,
    }
    (output_dir / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def validate_freeze(output_dir: Path = DEFAULT_OUTPUT) -> list[str]:
    manifest_path = output_dir / "freeze_manifest.json"
    if not manifest_path.is_file():
        return ["Freeze manifest is missing"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    for relative, expected in manifest.get("hashed_inputs", {}).items():
        path = ROOT / relative
        if not path.is_file() or digest(path) != expected:
            errors.append(f"Frozen input hash mismatch: {relative}")
    for section in ("development", "held_out_test"):
        path = output_dir / manifest[section]["file"]
        if not path.is_file() or digest(path) != manifest[section]["sha256"]:
            errors.append(f"Frozen {section} file hash mismatch")
    return errors


if __name__ == "__main__":
    try:
        result = freeze()
    except (FileExistsError, ValueError) as error:
        print(f"Synthetic freeze refused: {error}")
        raise SystemExit(1)
    print(f"Created {result['freeze_id']}: {result['development']['commands']} development commands; {result['held_out_test']['commands']} held-out commands locked.")
