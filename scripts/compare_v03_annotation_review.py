"""Compare one completed blind review with candidate gold without computing IAA."""

from __future__ import annotations

import argparse
import csv
import posixpath
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "versions" / "pilot_commands_v0_3_candidate.csv"

MAPPINGS = [
    ("reviewer_validity", "validity"),
    ("reviewer_intent", "canonical_intent"),
    ("reviewer_device_type", "device"),
    ("reviewer_location", "location"),
    ("reviewer_device_id", "device_id"),
    ("reviewer_action", "action"),
    ("reviewer_parameter_name", "parameter_name"),
    ("reviewer_parameter_value", "parameter_value"),
    ("reviewer_expected_response", "expected_response"),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _column_index(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference)
    if not letters:
        raise ValueError(f"Invalid XLSX cell reference: {reference}")
    result = 0
    for character in letters.group():
        result = result * 26 + ord(character) - ord("A") + 1
    return result - 1


def read_xlsx_review(path: Path) -> list[dict[str, str]]:
    """Read the visible Review table without requiring a third-party Excel engine."""
    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package_rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"

    with ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        review_sheet = next(
            (sheet for sheet in workbook.findall(f".//{{{main_ns}}}sheet") if sheet.get("name") == "Review"),
            None,
        )
        if review_sheet is None:
            raise ValueError("XLSX review must contain a sheet named 'Review'")

        relation_id = review_sheet.get(f"{{{rel_ns}}}id")
        relations = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(
            (
                relation.get("Target")
                for relation in relations.findall(f"{{{package_rel_ns}}}Relationship")
                if relation.get("Id") == relation_id
            ),
            None,
        )
        if not target:
            raise ValueError("Could not resolve the Review worksheet in XLSX")
        normalized_target = target.lstrip("/")
        sheet_path = posixpath.normpath(
            normalized_target if normalized_target.startswith("xl/") else posixpath.join("xl", normalized_target)
        )

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in shared_root.findall(f"{{{main_ns}}}si"):
                shared_strings.append("".join(node.text or "" for node in item.iter(f"{{{main_ns}}}t")))

        sheet = ET.fromstring(archive.read(sheet_path))
        rows: dict[int, dict[int, str]] = {}
        for row in sheet.findall(f".//{{{main_ns}}}row"):
            row_number = int(row.get("r", "0"))
            values: dict[int, str] = {}
            for cell in row.findall(f"{{{main_ns}}}c"):
                reference = cell.get("r", "")
                column = _column_index(reference)
                cell_type = cell.get("t")
                value_node = cell.find(f"{{{main_ns}}}v")
                if cell_type == "inlineStr":
                    value = "".join(node.text or "" for node in cell.iter(f"{{{main_ns}}}t"))
                elif value_node is None:
                    value = ""
                elif cell_type == "s":
                    value = shared_strings[int(value_node.text or "0")]
                elif cell_type == "b":
                    value = "TRUE" if value_node.text == "1" else "FALSE"
                else:
                    value = value_node.text or ""
                values[column] = value
            rows[row_number] = values

    header_row = next(
        (number for number, values in rows.items() if values.get(0) in {"command_id", "proposal_command_id"}),
        None,
    )
    if header_row is None:
        raise ValueError("Review sheet does not contain the expected command identifier table header")
    headers_by_column = rows[header_row]
    reviewer_name = rows.get(2, {}).get(1, "").strip()
    records: list[dict[str, str]] = []
    for row_number in sorted(number for number in rows if number > header_row):
        values = rows[row_number]
        if not values.get(0, "").strip():
            continue
        record = {header: values.get(column, "") for column, header in headers_by_column.items() if header}
        if not record.get("reviewer_name", "").strip() and reviewer_name:
            record["reviewer_name"] = reviewer_name
        records.append(record)
    return records


def read(path: Path) -> list[dict[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv(path)
    if suffix == ".xlsx":
        return read_xlsx_review(path)
    raise ValueError("Review input must be a .csv or .xlsx file")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reviews = read(args.review)
    gold = {row["command_id"]: row for row in read_csv(GOLD)}
    if len(reviews) != len(gold) or {row["command_id"] for row in reviews} != set(gold):
        raise ValueError("Review must contain every candidate command exactly once")
    if any(row.get("reviewer_decision") == "pending" for row in reviews):
        raise ValueError("Review is incomplete: pending decisions remain")
    if any(not row.get("reviewer_name", "").strip() for row in reviews):
        raise ValueError("Every reviewed row must identify the real reviewer")

    disagreements = []
    for review in reviews:
        expected = gold[review["command_id"]]
        fields = [review_field for review_field, gold_field in MAPPINGS if review.get(review_field, "").strip() != expected.get(gold_field, "").strip()]
        if fields:
            disagreements.append(
                {
                    "command_id": review["command_id"],
                    "command_text": review["command_text"],
                    "reviewer_name": review["reviewer_name"],
                    "disagreement_fields": "|".join(fields),
                    "adjudication_status": "pending",
                    "adjudication_notes": "",
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["command_id", "command_text", "reviewer_name", "disagreement_fields", "adjudication_status", "adjudication_notes"]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(disagreements)
    print(f"Compared {len(reviews)} reviewed rows; {len(disagreements)} require adjudication")
    print("No inter-annotator agreement statistic was computed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

