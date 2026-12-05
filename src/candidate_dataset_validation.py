"""Validate the inactive multi-device pilot-0.3.0 candidate dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "versions" / "pilot_commands_v0_3_candidate.csv"
HOME = ROOT / "config" / "versions" / "virtual_home_v0_2_candidate.json"
PROFILE = ROOT / "data" / "versions" / "dataset_profile_v0_3_candidate.json"
MANIFEST = ROOT / "data" / "versions" / "split_manifest_v0_3_candidate.json"
SCHEMA = ROOT / "data" / "versions" / "dataset_schema_v0_3_candidate.json"
REVIEW = ROOT / "data" / "versions" / "annotation_review_v0_3.csv"


def _parameter_invalid(rule: dict[str, Any], value: str) -> bool:
    if not rule or value == "":
        return True
    try:
        parsed = int(value)
    except ValueError:
        return True
    return not rule["minimum"] <= parsed <= rule["maximum"]


def validate_candidate() -> list[str]:
    errors: list[str] = []
    frame = pd.read_csv(DATASET, dtype=str, keep_default_na=False)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    home = json.loads(HOME.read_text(encoding="utf-8"))
    devices = {device["device_id"]: device for device in home["devices"]}
    by_type: dict[str, list[dict[str, Any]]] = {}
    for device in home["devices"]:
        by_type.setdefault(device["device_type"], []).append(device)

    if list(frame.columns) != schema["columns"]:
        errors.append("Candidate columns do not match schema order")
        return errors
    if len(frame) != 219 or frame["variation_group_id"].nunique() != 68:
        errors.append("Candidate must contain 219 rows and 68 groups")
    if not frame["command_id"].is_unique:
        errors.append("command_id values must be unique")
    if frame.groupby("variation_group_id")["split"].nunique().max() != 1:
        errors.append("Variation groups cross splits")

    semantic = [
        "canonical_intent", "device", "action", "parameter_name", "parameter_value",
        "validity", "ambiguity_type", "expected_response", "expected_state", "split",
    ]
    for group_id, group in frame.groupby("variation_group_id"):
        if any(group[column].nunique() != 1 for column in semantic):
            errors.append(f"{group_id}: inconsistent semantic labels")

    for row in frame.to_dict(orient="records"):
        label = row["command_id"]
        validity = row["validity"]
        device = devices.get(row["device_id"])
        if row["device_id"] and device is None:
            errors.append(f"{label}: unknown device_id")
            continue
        if device:
            if device["device_type"] != row["device"]:
                errors.append(f"{label}: device type mismatch")
            if row["location"] and device["location"] != row["location"]:
                errors.append(f"{label}: location/device mismatch")

        expected_response = "execute" if validity == "valid" else "clarify" if validity == "ambiguous" else "reject"
        if row["expected_response"] != expected_response:
            errors.append(f"{label}: incorrect response policy")
        expected_intent = row["action"] if validity == "valid" else "ambiguous" if validity == "ambiguous" else "invalid"
        if row["canonical_intent"] != expected_intent:
            errors.append(f"{label}: incorrect canonical intent")

        if validity == "valid":
            if device is None or row["action"] not in device["supported_actions"]:
                errors.append(f"{label}: valid request is not uniquely supported")
            else:
                rule = device["supported_actions"][row["action"]]
                if rule and _parameter_invalid(rule, row["parameter_value"]):
                    errors.append(f"{label}: valid parameter is invalid")
        elif validity == "ambiguous" and row["ambiguity_type"] == "multiple_matching_devices":
            if row["device_id"] or len(by_type.get(row["device"], [])) <= 1:
                errors.append(f"{label}: multiple-device ambiguity is not unresolved")
        elif validity == "unavailable_device":
            if row["device_id"] or row["device"] in by_type:
                errors.append(f"{label}: unavailable device is configured")
        elif validity == "unsupported_action":
            if device is None or row["action"] in device["supported_actions"]:
                errors.append(f"{label}: unsupported action annotation is invalid")
        elif validity == "invalid_parameter":
            if device is None or row["action"] not in device["supported_actions"]:
                errors.append(f"{label}: invalid parameter lacks supported device/action")
            elif not _parameter_invalid(device["supported_actions"][row["action"]], row["parameter_value"]):
                errors.append(f"{label}: invalid parameter is within constraints")
        elif validity == "malformed":
            if any(row[field] for field in ("device", "location", "device_id", "action", "parameter_name", "parameter_value")):
                errors.append(f"{label}: malformed row contains inferred semantics")

        state = json.loads(row["expected_state"])
        if validity != "valid" and state != {}:
            errors.append(f"{label}: non-valid row has expected state")

    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    if profile["row_count"] != len(frame) or profile["variation_group_count"] != frame["variation_group_id"].nunique():
        errors.append("Profile counts do not match candidate")
    if profile["split"] != frame["split"].value_counts().sort_index().to_dict():
        errors.append("Profile split counts do not match candidate")
    if profile["validity"] != frame["validity"].value_counts().sort_index().to_dict():
        errors.append("Profile validity counts do not match candidate")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest_pairs = {(group, split) for split, groups in manifest["groups"].items() for group in groups}
    data_pairs = set(frame[["variation_group_id", "split"]].itertuples(index=False, name=None))
    if manifest_pairs != data_pairs:
        errors.append("Split manifest does not match candidate")

    review = pd.read_csv(REVIEW, dtype=str, keep_default_na=False)
    if set(review["command_id"]) != set(frame["command_id"]):
        errors.append("Annotation review does not cover every command")
    if set(review["reviewer_decision"]) != {"pending"}:
        errors.append("Candidate review decisions must remain pending")
    return errors


def main() -> int:
    errors = validate_candidate()
    if errors:
        print(f"Candidate validation failed with {len(errors)} error(s):")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Candidate validation passed: 219 inactive synthetic rows in 68 group-safe groups; all annotations remain pending human review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

