"""Validate collected/adjudicated Phase 2 data before any model training."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "data" / "v1_0" / "collection_schema.json"

EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE = re.compile(r"(?<!\d)(?:\+?92|0)?3\d{2}[- ]?\d{7}(?!\d)")
CNIC = re.compile(r"(?<!\d)\d{5}[- ]?\d{7}[- ]?\d(?!\d)")
URL = re.compile(r"\bhttps?://|\bwww\.", re.I)
SENSITIVE_TERMS = re.compile(r"\b(?:password|passwd|pin code|wifi password|api key|token)\b", re.I)


def fold(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_file(path: Path, require_adjudicated: bool = False) -> list[str]:
    errors: list[str] = []
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != schema["columns"]:
            return ["Columns do not match v1.0 schema order"]
        rows = list(reader)
    if not rows:
        return ["Dataset contains no rows"]

    ids: set[str] = set()
    exact: dict[str, list[str]] = defaultdict(list)
    participant_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    lineage_splits: dict[str, set[str]] = defaultdict(set)
    controlled = schema["controlled_values"]

    for number, row in enumerate(rows, start=2):
        label = row["command_id"] or f"line {number}"
        if not row["command_id"] or row["command_id"] in ids:
            errors.append(f"{label}: command_id missing or duplicated")
        ids.add(row["command_id"])
        text = row["command_text"].strip()
        if not text:
            errors.append(f"{label}: command_text is empty")
        for name, pattern in (("email", EMAIL), ("phone", PHONE), ("CNIC", CNIC), ("URL", URL), ("credential term", SENSITIVE_TERMS)):
            if pattern.search(text):
                errors.append(f"{label}: possible personal/sensitive content ({name})")
        for field, allowed in controlled.items():
            if row[field] not in allowed:
                errors.append(f"{label}: invalid {field}={row[field]!r}")
        if row["source_type"] == "participant" and not row["participant_id"]:
            errors.append(f"{label}: participant source lacks anonymous participant_id")
        if not row["scenario_id"] or not row["semantic_group_id"] or not row["source_lineage"]:
            errors.append(f"{label}: scenario, semantic group, and lineage are required")
        expected = "execute" if row["validity"] == "valid" else "clarify" if row["validity"] == "ambiguous" else "reject"
        if row["expected_response"] != expected:
            errors.append(f"{label}: expected_response conflicts with validity")
        if require_adjudicated and row["adjudication_status"] not in {"not_required", "resolved"}:
            errors.append(f"{label}: annotation is not adjudicated")
        normalized = fold(text)
        if normalized:
            exact[normalized].append(label)
        split = row["split"]
        if split != "unassigned":
            if row["participant_id"]:
                participant_splits[row["participant_id"]].add(split)
            group_splits[row["semantic_group_id"]].add(split)
            lineage_splits[row["source_lineage"]].add(split)

    for text, command_ids in exact.items():
        if len(command_ids) > 1:
            errors.append(f"Exact normalized duplicate across commands: {command_ids}")
    for kind, mapping in (("participant", participant_splits), ("semantic group", group_splits), ("source lineage", lineage_splits)):
        for key, splits in mapping.items():
            if len(splits) > 1:
                errors.append(f"{kind} {key!r} crosses splits: {sorted(splits)}")
    return errors


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--require-adjudicated", action="store_true")
    args = parser.parse_args()
    errors = validate_file(args.dataset, args.require_adjudicated)
    if errors:
        print(f"v1.0 validation failed with {len(errors)} error(s):")
        for error in errors:
            print(f"- {error}")
        return 1
    print("v1.0 validation passed: schema, privacy, labels, duplicates, adjudication, and split isolation are consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
