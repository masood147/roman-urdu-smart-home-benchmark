"""Validate raw Phase 2 participant responses before annotation."""

from __future__ import annotations

from collections import Counter
import argparse
import csv
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_v1_dataset import CNIC, EMAIL, PHONE, SENSITIVE_TERMS, URL, fold


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "data" / "v1_0" / "raw_collection_schema.json"
SCENARIOS = ROOT / "data" / "v1_0" / "scenario_bank.csv"


def validate_raw(path: Path) -> tuple[list[str], dict[str, int]]:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != schema["columns"]:
            return ["Columns do not match raw v1.0 schema order"], {}
        rows = list(reader)
    if not rows:
        return ["Raw collection contains no responses"], {}

    with SCENARIOS.open(encoding="utf-8", newline="") as handle:
        scenarios = {row["scenario_id"]: row for row in csv.DictReader(handle)}
    participant_pattern = re.compile(schema["rules"]["participant_id_pattern"])
    response_pattern = re.compile(schema["rules"]["response_id_pattern"])
    errors: list[str] = []
    response_ids: set[str] = set()
    unique_text: dict[tuple[str, str], str] = {}
    participant_counts: Counter[str] = Counter()

    for line, row in enumerate(rows, start=2):
        label = row["response_id"] or f"line {line}"
        if not response_pattern.fullmatch(row["response_id"]):
            errors.append(f"{label}: invalid response_id")
        if row["response_id"] in response_ids:
            errors.append(f"{label}: duplicated response_id")
        response_ids.add(row["response_id"])
        if not participant_pattern.fullmatch(row["participant_id"]):
            errors.append(f"{label}: participant_id must be anonymous p_####")
        participant_counts[row["participant_id"]] += 1
        scenario = scenarios.get(row["scenario_id"])
        if scenario is None:
            errors.append(f"{label}: unknown scenario_id")
        elif scenario["collection_source"] != "participant":
            errors.append(f"{label}: scenario is not approved for participant collection")
        text = row["command_text"].strip()
        if not text:
            errors.append(f"{label}: command_text is empty")
        for name, pattern in (("email", EMAIL), ("phone", PHONE), ("CNIC", CNIC), ("URL", URL), ("credential term", SENSITIVE_TERMS)):
            if pattern.search(text):
                errors.append(f"{label}: possible personal/sensitive content ({name})")
        key = (row["participant_id"], fold(text))
        if key[1] and key in unique_text:
            errors.append(f"{label}: duplicates {unique_text[key]} for the same participant")
        unique_text[key] = label
        if row["consent_confirmed"] != "yes":
            errors.append(f"{label}: consent is not confirmed")
        if not row["submission_batch"].strip():
            errors.append(f"{label}: submission_batch is required")

    summary = {
        "responses": len(rows),
        "participants": len(participant_counts),
        "scenarios": len({row["scenario_id"] for row in rows}),
    }
    return errors, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_csv", type=Path)
    args = parser.parse_args()
    errors, summary = validate_raw(args.raw_csv)
    if errors:
        print(f"Raw v1.0 validation failed with {len(errors)} error(s):")
        for error in errors:
            print(f"- {error}")
        return 1
    print(
        "Raw v1.0 validation passed: "
        f"{summary['responses']} responses, {summary['participants']} participants, "
        f"{summary['scenarios']} scenarios; consent, anonymity, privacy, and duplicates checked."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
