"""Validate and de-identify the exported Google Sheet of human commands.

The input may be a CSV file or an XLSX workbook containing a
``Command_Collection`` worksheet. The command text is preserved exactly as
entered; names are separated from the research dataset.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any


EXPECTED_COLUMNS = [
    "command_id",
    "participant_name",
    "participant_code",
    "scenario_id",
    "scenario_prompt",
    "raw_command_text",
    "collection_mode",
    "age_range",
    "primary_language",
    "roman_urdu_frequency",
    "consent",
]
PUBLIC_COLUMNS = [column for column in EXPECTED_COLUMNS if column != "participant_name"]
SCENARIOS = {f"S{i:02d}" for i in range(1, 11)}
COLLECTION_MODES = {"In-person", "Online form", "Messaging"}
AGE_RANGES = {"18-24", "25-34", "35-44", "45+"}
LANGUAGES = {"Urdu", "Punjabi", "Pashto", "Saraiki", "English", "Other"}
FREQUENCIES = {"Daily", "Sometimes", "Rarely"}

EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE = re.compile(r"(?<!\d)(?:\+?92[-\s]?)?0?3\d{2}[-\s]?\d{7}(?!\d)")
CNIC = re.compile(r"(?<!\d)\d{5}[-\s]?\d{7}[-\s]?\d(?!\d)")
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
PARTICIPANT_CODE = re.compile(r"P\d{3,4}", re.I)
COMMAND_ID = re.compile(r"H(?:\d{3}|1000)", re.I)


def folded(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.casefold() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    if path.suffix.casefold() in {".xlsx", ".xlsm"}:
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - environment message
            raise SystemExit("XLSX import requires pandas/openpyxl; export Google Sheet as CSV instead.") from exc
        raw = pd.read_excel(
            path,
            sheet_name="Command_Collection",
            header=None,
            dtype=str,
            keep_default_na=False,
        )
        header_matches = raw.index[
            raw.apply(
                lambda row: [str(value).strip() for value in row.iloc[: len(EXPECTED_COLUMNS)]]
                == EXPECTED_COLUMNS,
                axis=1,
            )
        ].tolist()
        if not header_matches:
            raise SystemExit("Could not find the expected Command_Collection header row")
        header_row = int(header_matches[0])
        frame = pd.read_excel(
            path,
            sheet_name="Command_Collection",
            header=header_row,
            dtype=str,
            keep_default_na=False,
        )
        return frame.to_dict(orient="records")
    raise SystemExit("Input must be a .csv, .xlsx, or .xlsm file")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def validate(input_path: Path, output_dir: Path) -> dict[str, Any]:
    rows = read_rows(input_path)
    if not rows:
        raise SystemExit("No rows found in the collection export")
    actual_columns = list(rows[0])
    missing = [column for column in EXPECTED_COLUMNS if column not in actual_columns]
    if missing:
        raise SystemExit(f"Missing required columns: {', '.join(missing)}")

    accepted: list[dict[str, str]] = []
    quarantined: list[dict[str, str]] = []
    identity_by_code: dict[str, str] = {}
    seen_command_ids: set[str] = set()
    seen_text: dict[str, str] = {}
    warnings: list[dict[str, str]] = []
    exclusion_counts: Counter[str] = Counter()

    for sheet_row, source in enumerate(rows, start=7):
        row = {column: str(source.get(column, "")) for column in EXPECTED_COLUMNS}
        text = row["raw_command_text"]
        if not text.strip():
            continue
        errors: list[str] = []
        command_id = row["command_id"].strip().upper()
        participant_code = row["participant_code"].strip().upper()
        scenario_id = row["scenario_id"].strip().upper()
        consent = row["consent"].strip().casefold()

        if not COMMAND_ID.fullmatch(command_id):
            errors.append("invalid_command_id")
        elif command_id in seen_command_ids:
            errors.append("duplicate_command_id")
        seen_command_ids.add(command_id)
        if not PARTICIPANT_CODE.fullmatch(participant_code):
            errors.append("invalid_participant_code")
        if scenario_id not in SCENARIOS:
            errors.append("invalid_scenario_id")
        if consent != "yes":
            errors.append("consent_not_yes")
        if row["collection_mode"].strip() not in COLLECTION_MODES:
            errors.append("invalid_collection_mode")
        if row["age_range"].strip() not in AGE_RANGES:
            errors.append("invalid_age_range")
        if row["primary_language"].strip() not in LANGUAGES:
            errors.append("invalid_primary_language")
        if row["roman_urdu_frequency"].strip() not in FREQUENCIES:
            errors.append("invalid_roman_urdu_frequency")
        if EMAIL.search(text) or PHONE.search(text) or CNIC.search(text) or URL.search(text):
            errors.append("possible_personal_information_in_command")

        normalized = folded(text)
        if normalized in seen_text:
            errors.append("duplicate_command_text")
        elif normalized:
            seen_text[normalized] = command_id
        if len(normalized.split()) < 2:
            warnings.append({"command_id": command_id, "warning": "very_short_command"})

        name = row["participant_name"].strip()
        if participant_code and name:
            previous = identity_by_code.get(participant_code)
            if previous and previous.casefold() != name.casefold():
                errors.append("participant_code_has_multiple_names")
            else:
                identity_by_code[participant_code] = name
        elif participant_code and not name:
            warnings.append({"command_id": command_id, "warning": "participant_name_missing"})

        row["command_id"] = command_id
        row["participant_code"] = participant_code
        row["scenario_id"] = scenario_id
        public_row = {column: row[column] for column in PUBLIC_COLUMNS}
        public_row["source_sheet_row"] = str(sheet_row)
        public_row["command_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if errors:
            reason = ";".join(sorted(set(errors)))
            public_row["exclusion_reason"] = reason
            quarantined.append(public_row)
            exclusion_counts.update(set(errors))
        else:
            accepted.append(public_row)

    output_dir.mkdir(parents=True, exist_ok=True)
    public_fields = PUBLIC_COLUMNS + ["source_sheet_row", "command_sha256"]
    write_csv(output_dir / "human_commands_deidentified.csv", public_fields, accepted)
    write_csv(output_dir / "human_commands_quarantine.csv", public_fields + ["exclusion_reason"], quarantined)
    write_csv(
        output_dir / "participant_identity_map_RESTRICTED.csv",
        ["participant_code", "participant_name"],
        [{"participant_code": code, "participant_name": name} for code, name in sorted(identity_by_code.items())],
    )
    write_csv(output_dir / "quality_warnings.csv", ["command_id", "warning"], warnings)

    participants = Counter(row["participant_code"] for row in accepted)
    scenarios = Counter(row["scenario_id"] for row in accepted)
    report = {
        "source_file": input_path.name,
        "nonempty_commands": len(accepted) + len(quarantined),
        "accepted_commands": len(accepted),
        "quarantined_commands": len(quarantined),
        "accepted_participants": len(participants),
        "accepted_scenarios": dict(sorted(scenarios.items())),
        "commands_per_participant": dict(sorted(participants.items())),
        "exclusion_reasons": dict(sorted(exclusion_counts.items())),
        "warnings": len(warnings),
        "ready_for_annotation": bool(accepted) and not quarantined,
        "privacy_note": "Names are excluded from the research dataset and stored only in the restricted identity map.",
    }
    (output_dir / "human_collection_quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Google Sheets export (.csv or .xlsx)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/human_collection_import"))
    args = parser.parse_args()
    report = validate(args.input.resolve(), args.output_dir.resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ready_for_annotation"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
