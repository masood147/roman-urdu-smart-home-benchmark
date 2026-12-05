"""Build two blinded annotation packages and an adjudication scaffold."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random


LABEL_COLUMNS = [
    "annotation_id",
    "scenario_id",
    "raw_command_text",
    "validity",
    "device_type",
    "location",
    "action",
    "parameter_value",
    "exclude",
    "exclusion_reason",
    "notes",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_package(path: Path, rows: list[dict[str, str]], seed: int, prefix: str) -> list[dict[str, str]]:
    ordered = list(rows)
    random.Random(seed).shuffle(ordered)
    mapping = []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        for index, row in enumerate(ordered, start=1):
            annotation_id = f"{prefix}{index:04d}"
            writer.writerow({
                "annotation_id": annotation_id,
                "scenario_id": row["scenario_id"],
                "raw_command_text": row["raw_command_text"],
                "validity": "",
                "device_type": "",
                "location": "",
                "action": "",
                "parameter_value": "",
                "exclude": "",
                "exclusion_reason": "",
                "notes": "",
            })
            mapping.append({
                "annotation_id": annotation_id,
                "command_id": row["command_id"],
                "participant_code": row["participant_code"],
                "source_sheet_row": row["source_sheet_row"],
            })
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.input_csv.resolve()
    output = args.output_dir.resolve()
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("No retained commands")
    output.mkdir(parents=True, exist_ok=True)
    a_path = output / "annotator_A_blind.csv"
    b_path = output / "annotator_B_blind.csv"
    mapping_a = write_package(a_path, rows, 202601, "A")
    mapping_b = write_package(b_path, rows, 202602, "B")
    key_path = output / "annotation_mapping_RESTRICTED.csv"
    with key_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["package", "annotation_id", "command_id", "participant_code", "source_sheet_row"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({"package": "A", **row} for row in mapping_a)
        writer.writerows({"package": "B", **row} for row in mapping_b)
    adjudication_path = output / "adjudication_scaffold.csv"
    with adjudication_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [
            "command_id", "participant_code", "scenario_id", "raw_command_text",
            "annotator_A_validity", "annotator_B_validity", "validity_agreement",
            "adjudicated_validity", "adjudicated_device_type", "adjudicated_location",
            "adjudicated_action", "adjudicated_parameter_value", "adjudication_notes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "command_id": row["command_id"],
                "participant_code": row["participant_code"],
                "scenario_id": row["scenario_id"],
                "raw_command_text": row["raw_command_text"],
            })
    manifest = {
        "commands": len(rows),
        "participant_codes": len({row["participant_code"] for row in rows}),
        "names_in_packages": False,
        "model_predictions_in_packages": False,
        "annotator_A_seed": 202601,
        "annotator_B_seed": 202602,
        "input_sha256": digest(source),
        "annotator_A_sha256": digest(a_path),
        "annotator_B_sha256": digest(b_path),
        "restricted_mapping_sha256": digest(key_path),
        "adjudication_scaffold_sha256": digest(adjudication_path),
        "runner_sha256": digest(Path(__file__)),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
