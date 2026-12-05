"""Validate two blind annotation files and produce agreement/adjudication artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

import pandas as pd


FIELDS = ["validity", "device_type", "location", "action", "parameter_value", "exclude"]
REQUIRED_COLUMNS = ["annotation_id", "raw_command_text", *FIELDS, "exclusion_reason", "notes"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_annotation(path: Path) -> pd.DataFrame:
    if path.suffix.casefold() == ".csv":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif path.suffix.casefold() in {".xlsx", ".xlsm"}:
        raw = pd.read_excel(path, sheet_name="Annotation", header=None, dtype=str, keep_default_na=False)
        header_rows = raw.index[raw.iloc[:, 0].eq("annotation_id")].tolist()
        if not header_rows:
            raise ValueError(f"Annotation header not found: {path}")
        frame = pd.read_excel(path, sheet_name="Annotation", header=int(header_rows[0]), dtype=str, keep_default_na=False)
    else:
        raise ValueError(f"Unsupported annotation file: {path}")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} missing columns: {missing}")
    frame = frame[frame["annotation_id"].str.strip().ne("")].copy()
    for column in frame.columns:
        frame[column] = frame[column].astype(str).str.strip()
    return frame


def read_mapping(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    expected = {"package", "annotation_id", "command_id", "participant_code", "source_sheet_row"}
    if not expected.issubset(frame.columns):
        raise ValueError("Restricted mapping schema mismatch")
    return frame


def cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if not left:
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts, right_counts = Counter(left), Counter(right)
    labels = set(left_counts) | set(right_counts)
    expected = sum((left_counts[label] / len(left)) * (right_counts[label] / len(right)) for label in labels)
    if expected == 1:
        return 1.0 if observed == 1 else None
    return (observed - expected) / (1 - expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotator_a", type=Path)
    parser.add_argument("annotator_b", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true", help="Write a readiness report without producing agreement results.")
    args = parser.parse_args()
    a_path, b_path, mapping_path = args.annotator_a.resolve(), args.annotator_b.resolve(), args.mapping.resolve()
    a, b, mapping = read_annotation(a_path), read_annotation(b_path), read_mapping(mapping_path)
    map_a = mapping[mapping["package"] == "A"]
    map_b = mapping[mapping["package"] == "B"]
    if len(a) != len(map_a) or len(b) != len(map_b):
        raise ValueError("Annotation row count does not match restricted mapping")
    a = a.merge(map_a, on="annotation_id", validate="one_to_one")
    b = b.merge(map_b, on="annotation_id", validate="one_to_one")
    if set(a["command_id"]) != set(b["command_id"]):
        raise ValueError("Annotator packages do not cover the same command IDs")
    blank_counts = {
        "A": {field: int(a[field].eq("").sum()) for field in FIELDS},
        "B": {field: int(b[field].eq("").sum()) for field in FIELDS},
    }
    incomplete = any(value for package in blank_counts.values() for field, value in package.items() if field in {"validity", "exclude"})
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    readiness = {
        "annotator_A_rows": len(a),
        "annotator_B_rows": len(b),
        "same_command_ids": True,
        "blank_counts": blank_counts,
        "complete_for_agreement": not incomplete,
        "annotator_A_sha256": digest(a_path),
        "annotator_B_sha256": digest(b_path),
        "mapping_sha256": digest(mapping_path),
    }
    (output / "annotation_readiness.json").write_text(json.dumps(readiness, indent=2) + "\n", encoding="utf-8")
    if incomplete:
        print(json.dumps(readiness, indent=2))
        if args.allow_incomplete:
            return 0
        raise SystemExit("Annotations are incomplete; agreement calculation refused")

    merged = a.merge(b, on="command_id", suffixes=("_A", "_B"), validate="one_to_one")
    metrics = {}
    for field in FIELDS:
        left, right = merged[f"{field}_A"].tolist(), merged[f"{field}_B"].tolist()
        metrics[field] = {
            "rows": len(merged),
            "agreement_count": sum(x == y for x, y in zip(left, right)),
            "raw_agreement": sum(x == y for x, y in zip(left, right)) / len(merged),
            "cohen_kappa": cohen_kappa(left, right),
        }
    disagreement = pd.Series(False, index=merged.index)
    for field in FIELDS:
        disagreement |= merged[f"{field}_A"].ne(merged[f"{field}_B"])
    disagreements = merged[disagreement].copy()
    disagreement_path = output / "annotation_disagreements.csv"
    disagreements.to_csv(disagreement_path, index=False, encoding="utf-8-sig")
    adjudication = pd.DataFrame({
        "command_id": disagreements["command_id"],
        "participant_code": disagreements["participant_code_A"],
        "raw_command_text": disagreements["raw_command_text_A"],
    })
    for field in FIELDS:
        adjudication[f"annotator_A_{field}"] = disagreements[f"{field}_A"].to_numpy()
        adjudication[f"annotator_B_{field}"] = disagreements[f"{field}_B"].to_numpy()
        adjudication[f"adjudicated_{field}"] = ""
    adjudication["adjudication_notes"] = ""
    adjudication_path = output / "adjudication_required.csv"
    adjudication.to_csv(adjudication_path, index=False, encoding="utf-8-sig")
    report = {
        "commands": len(merged),
        "disagreement_commands": len(disagreements),
        "all_field_agreement_commands": len(merged) - len(disagreements),
        "metrics": metrics,
        "blind_annotation_claim_allowed": True,
        "adjudication_complete": len(disagreements) == 0,
    }
    report_path = output / "annotation_agreement.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        **{key: readiness[key] for key in ("annotator_A_sha256", "annotator_B_sha256", "mapping_sha256")},
        "readiness_sha256": digest(output / "annotation_readiness.json"),
        "agreement_sha256": digest(report_path),
        "disagreements_sha256": digest(disagreement_path),
        "adjudication_sha256": digest(adjudication_path),
        "runner_sha256": digest(Path(__file__)),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
