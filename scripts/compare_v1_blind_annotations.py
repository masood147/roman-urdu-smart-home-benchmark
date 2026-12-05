"""Validate and compare completed Phase 2 blind annotation packages."""

from __future__ import annotations

from collections import Counter
import argparse
import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_v1_blind_annotation_packages import FIELDS


LABEL_FIELDS = [
    "device_type", "device_id", "location", "action", "parameter_name", "parameter_value",
    "validity", "ambiguity_type", "expected_response", "variation_type", "code_mixing",
    "review_decision",
]
VALIDITY = {"valid", "ambiguous", "unavailable_device", "unsupported_action", "invalid_parameter", "malformed"}
AMBIGUITY = {"none", "multiple_matching_devices", "missing_device", "missing_location", "missing_action", "conflicting_actions", "unclear_reference"}
EXPECTED = {"execute", "clarify", "reject"}
CODE_MIXING = {"roman_urdu_only", "roman_urdu_english", "english_dominant"}
DECISIONS = {"accept", "questionable", "reject_example"}


def read_completed(path: Path, label: str) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{label}: columns do not match the blind annotation schema")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{label}: package is empty")
    indexed: dict[str, dict[str, str]] = {}
    for line, row in enumerate(rows, start=2):
        item = row["annotation_item_id"]
        if not item or item in indexed:
            raise ValueError(f"{label}: missing or duplicate annotation_item_id at line {line}")
        if not row["command_text"].strip():
            raise ValueError(f"{label}: empty command text for {item}")
        if row["validity"] not in VALIDITY:
            raise ValueError(f"{label}: incomplete/invalid validity for {item}")
        if row["ambiguity_type"] not in AMBIGUITY:
            raise ValueError(f"{label}: incomplete/invalid ambiguity_type for {item}")
        if row["expected_response"] not in EXPECTED:
            raise ValueError(f"{label}: incomplete/invalid expected_response for {item}")
        if row["code_mixing"] not in CODE_MIXING:
            raise ValueError(f"{label}: incomplete/invalid code_mixing for {item}")
        if row["review_decision"] not in DECISIONS:
            raise ValueError(f"{label}: review remains pending or invalid for {item}")
        expected = "execute" if row["validity"] == "valid" else "clarify" if row["validity"] == "ambiguous" else "reject"
        if row["expected_response"] != expected:
            raise ValueError(f"{label}: validity/expected_response conflict for {item}")
        indexed[item] = row
    return indexed


def cohen_kappa(first: list[str], second: list[str]) -> float | None:
    if len(first) != len(second) or not first:
        return None
    observed = sum(a == b for a, b in zip(first, second)) / len(first)
    counts_a, counts_b = Counter(first), Counter(second)
    labels = set(counts_a) | set(counts_b)
    expected = sum((counts_a[x] / len(first)) * (counts_b[x] / len(first)) for x in labels)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1.0 - expected)


def compare(package_a: Path, package_b: Path, output: Path, report: Path) -> dict:
    first = read_completed(package_a, "Annotator A")
    second = read_completed(package_b, "Annotator B")
    if set(first) != set(second):
        raise ValueError("Annotator packages contain different annotation-item sets")
    disagreements = []
    agreement_counts = Counter()
    ordered_ids = sorted(first)
    for item in ordered_ids:
        a, b = first[item], second[item]
        if a["command_text"] != b["command_text"]:
            raise ValueError(f"Command text differs between packages for {item}")
        differing = [field for field in LABEL_FIELDS if a[field] != b[field]]
        for field in LABEL_FIELDS:
            agreement_counts[field] += a[field] == b[field]
        if differing:
            row = {"annotation_item_id": item, "command_text": a["command_text"], "disagreement_fields": "|".join(differing)}
            for field in LABEL_FIELDS:
                row[f"a_{field}"] = a[field]
                row[f"b_{field}"] = b[field]
                row[f"final_{field}"] = ""
            row["adjudication_status"] = "pending"
            row["adjudication_notes"] = ""
            disagreements.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    output_fields = ["annotation_item_id", "command_text", "disagreement_fields"]
    for field in LABEL_FIELDS:
        output_fields.extend([f"a_{field}", f"b_{field}", f"final_{field}"])
    output_fields.extend(["adjudication_status", "adjudication_notes"])
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(disagreements)

    n = len(ordered_ids)
    result = {
        "status": "adjudication_pending" if disagreements else "no_disagreements",
        "items": n,
        "disagreements": len(disagreements),
        "exact_agreement": {field: agreement_counts[field] / n for field in LABEL_FIELDS},
        "cohen_kappa": {
            field: cohen_kappa([first[x][field] for x in ordered_ids], [second[x][field] for x in ordered_ids])
            for field in ("validity", "action", "code_mixing", "review_decision")
        },
        "warning": "Agreement describes completed annotations only; do not interpret as model performance.",
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotator_a", type=Path)
    parser.add_argument("annotator_b", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(args.annotator_a, args.annotator_b, args.output, args.report)
    except ValueError as error:
        print(error)
        return 1
    print(f"Compared {result['items']} completed items; {result['disagreements']} require adjudication.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
