"""Validate the inactive pilot-0.4.0 candidate without processing held-out text."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "versions" / "pilot_commands_v0_4_candidate.csv"
HOME = ROOT / "config" / "versions" / "virtual_home_v0_2_candidate.json"
PROFILE = ROOT / "data" / "versions" / "dataset_profile_v0_4_candidate.json"
MANIFEST = ROOT / "data" / "versions" / "split_manifest_v0_4_candidate.json"
SCHEMA = ROOT / "data" / "versions" / "dataset_schema_v0_3_candidate.json"


def _invalid(rule: dict[str, Any], value: str) -> bool:
    if not rule or value == "":
        return True
    try:
        parsed = int(value)
    except ValueError:
        return True
    return not rule["minimum"] <= parsed <= rule["maximum"]


def validate_candidate_v04() -> list[str]:
    errors: list[str] = []
    frame = pd.read_csv(DATASET, dtype=str, keep_default_na=False)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    home = json.loads(HOME.read_text(encoding="utf-8"))
    devices = {item["device_id"]: item for item in home["devices"]}
    by_type: dict[str, list[dict[str, Any]]] = {}
    for item in home["devices"]:
        by_type.setdefault(item["device_type"], []).append(item)

    if list(frame.columns) != schema["columns"]:
        return ["Candidate columns do not match schema order"]
    if len(frame) != 243 or frame["variation_group_id"].nunique() != 76:
        errors.append("v0.4 must contain 243 rows and 76 groups")
    if not frame["command_id"].is_unique:
        errors.append("command_id values must be unique")
    if frame.groupby("variation_group_id")["split"].nunique().max() != 1:
        errors.append("Variation groups cross splits")
    if frame["command_text"].str.strip().str.casefold().duplicated().any():
        errors.append("Exact command duplicates exist")

    semantic = [
        "canonical_intent", "device", "action",
        "parameter_name", "parameter_value", "validity", "ambiguity_type",
        "expected_response", "expected_state", "split",
    ]
    for group_id, group in frame.groupby("variation_group_id"):
        if any(group[column].nunique() != 1 for column in semantic):
            errors.append(f"{group_id}: inconsistent semantic labels")

    for row in frame.to_dict(orient="records"):
        validity = row["validity"]
        device = devices.get(row["device_id"])
        if row["device_id"] and device is None:
            errors.append(f"{row['command_id']}: unknown device_id")
            continue
        if device and device["device_type"] != row["device"]:
            errors.append(f"{row['command_id']}: device type mismatch")
        if device and row["location"] and device["location"] != row["location"]:
            errors.append(f"{row['command_id']}: location/device mismatch")
        expected = "execute" if validity == "valid" else "clarify" if validity == "ambiguous" else "reject"
        if row["expected_response"] != expected:
            errors.append(f"{row['command_id']}: incorrect response policy")
        intent = row["action"] if validity == "valid" else "ambiguous" if validity == "ambiguous" else "invalid"
        if row["canonical_intent"] != intent:
            errors.append(f"{row['command_id']}: incorrect canonical intent")
        if validity == "unavailable_device" and (row["device_id"] or row["device"] in by_type):
            errors.append(f"{row['command_id']}: unavailable device is configured")
        if validity == "unsupported_action" and (device is None or row["action"] in device["supported_actions"]):
            errors.append(f"{row['command_id']}: unsupported action annotation is invalid")
        if validity == "invalid_parameter":
            if device is None or row["action"] not in device["supported_actions"]:
                errors.append(f"{row['command_id']}: invalid parameter lacks supported action")
            elif not _invalid(device["supported_actions"][row["action"]], row["parameter_value"]):
                errors.append(f"{row['command_id']}: parameter is not invalid")
        if validity == "malformed" and any(row[field] for field in ("device", "location", "device_id", "action", "parameter_name", "parameter_value")):
            errors.append(f"{row['command_id']}: malformed row contains semantics")

    if profile["row_count"] != len(frame) or profile["group_count"] != frame["variation_group_id"].nunique():
        errors.append("Profile counts do not match")
    if profile["split_counts"] != frame["split"].value_counts().sort_index().to_dict():
        errors.append("Profile split counts do not match")
    manifest_pairs = set(manifest["group_to_split"].items())
    data_pairs = set(frame[["variation_group_id", "split"]].itertuples(index=False, name=None))
    if manifest_pairs != data_pairs:
        errors.append("Split manifest does not match")
    required = {"valid": 3, "ambiguous": 4, "unavailable_device": 3, "unsupported_action": 3, "invalid_parameter": 3, "malformed": 3}
    if profile["test_group_counts_by_validity"] != required:
        errors.append("Test-group coverage does not match the v0.4 design")
    if profile["held_out_processed"] or profile["candidate_activation_ready"]:
        errors.append("Inactive candidate safety flags are incorrect")
    return errors


def main() -> int:
    errors = validate_candidate_v04()
    if errors:
        print(f"v0.4 validation failed with {len(errors)} error(s):")
        for error in errors:
            print(f"- {error}")
        return 1
    print("v0.4 validation passed: 243 rows, 76 group-safe groups, rejection categories have three test groups, held-out unprocessed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
