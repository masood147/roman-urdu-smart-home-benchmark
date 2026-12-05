"""Build two independent blind annotation packages from validated raw responses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_v1_raw_collection import validate_raw


FIELDS = [
    "annotation_item_id", "command_text", "device_type", "device_id", "location",
    "action", "parameter_name", "parameter_value", "validity", "ambiguity_type",
    "expected_response", "variation_type", "code_mixing", "review_decision", "review_notes",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_package(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build(raw_path: Path, output_dir: Path, manifest_path: Path, seed: int = 2026) -> dict:
    errors, summary = validate_raw(raw_path)
    if errors:
        raise ValueError("Raw collection failed validation: " + "; ".join(errors))
    with raw_path.open(encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))

    base_rows = []
    mapping = []
    for index, raw in enumerate(raw_rows, start=1):
        item_id = f"ann_{index:06d}"
        base_rows.append({
            "annotation_item_id": item_id,
            "command_text": raw["command_text"],
            "device_type": "", "device_id": "", "location": "", "action": "",
            "parameter_name": "", "parameter_value": "", "validity": "",
            "ambiguity_type": "", "expected_response": "", "variation_type": "",
            "code_mixing": "", "review_decision": "pending", "review_notes": "",
        })
        mapping.append({"annotation_item_id": item_id, "response_id": raw["response_id"]})

    output_dir.mkdir(parents=True, exist_ok=True)
    first = list(base_rows)
    second = list(base_rows)
    random.Random(seed).shuffle(first)
    random.Random(seed + 1).shuffle(second)
    package_a = output_dir / "annotator_a_blind.csv"
    package_b = output_dir / "annotator_b_blind.csv"
    mapping_path = output_dir / "private_response_mapping.csv"
    write_package(package_a, first)
    write_package(package_b, second)
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["annotation_item_id", "response_id"])
        writer.writeheader()
        writer.writerows(mapping)

    manifest = {
        "status": "annotation_pending",
        "seed": seed,
        "raw_input_sha256": digest(raw_path),
        "counts": summary,
        "blind_fields_excluded": [
            "participant_id", "scenario_id", "scenario_text", "validity_target",
            "other_annotator_decisions", "gold_labels", "model_predictions",
        ],
        "packages": {
            "annotator_a": {"file": str(package_a), "sha256": digest(package_a)},
            "annotator_b": {"file": str(package_b), "sha256": digest(package_b)},
        },
        "private_mapping": {"file": str(mapping_path), "sha256": digest(mapping_path)},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        manifest = build(args.raw_csv, args.output_dir, args.manifest, args.seed)
    except ValueError as error:
        print(error)
        return 1
    print(f"Created two blind packages for {manifest['counts']['responses']} responses; all decisions remain pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
