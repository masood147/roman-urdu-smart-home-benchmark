"""Validate the Phase 1 pilot dataset without interpreting command text."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "pilot_commands.csv"
DEFAULT_HOME = PROJECT_ROOT / "config" / "virtual_home.json"

REQUIRED_COLUMNS = [
    "command_id", "command_text", "canonical_intent", "device", "action",
    "parameter_name", "parameter_value", "validity", "ambiguity_type",
    "expected_response", "expected_state", "variation_group_id",
    "variation_type", "source_type", "split",
]
VALIDITY = {"valid", "ambiguous", "unavailable_device", "unsupported_action", "invalid_parameter", "malformed"}
RESPONSES = {"execute", "clarify", "reject"}
SPLITS = {"train", "validation", "test"}
AMBIGUITIES = {"none", "missing_action", "unclear_action", "missing_device", "missing_parameter"}
VARIATION_TYPES = {
    "canonical", "word_join", "vowel_omission", "lexical_variant",
    "paraphrase", "code_mixed", "politeness", "numeric_word",
    "token_deletion", "vague_verb", "malformed_noise", "abbreviation",
}


def _home_index(home: dict) -> dict[str, list[dict]]:
    index: dict[str, list[dict]] = {}
    for device in home.get("devices", []):
        index.setdefault(device["device_type"], []).append(device)
    return index


def _parameter_error(rule: dict, parameter_name: str, parameter_value: str) -> str | None:
    """Return the parameter error encoded by a dataset row, if any."""
    if not rule:
        return "unexpected_parameter" if parameter_name or parameter_value else None
    required_name = rule.get("parameter", "")
    if parameter_name != required_name or parameter_value == "":
        return "missing_parameter"
    if rule.get("type") == "integer":
        try:
            value = int(parameter_value)
        except ValueError:
            return "invalid_parameter_type"
        if not rule["minimum"] <= value <= rule["maximum"]:
            return "invalid_parameter_range"
    return None


def _expected_delta(action: str, rule: dict, parameter_value: str) -> dict | None:
    """Derive the state delta required by a valid annotated request."""
    fixed = {
        "turn_on": {"power": "on"},
        "turn_off": {"power": "off"},
        "open": {"position": "open"},
        "close": {"position": "closed"},
    }
    if action in fixed:
        return fixed[action]
    if rule and rule.get("type") == "integer":
        try:
            return {rule["parameter"]: int(parameter_value)}
        except ValueError:
            return None
    return None


def validate_dataset(dataset_path: Path = DEFAULT_DATASET, home_path: Path = DEFAULT_HOME) -> list[str]:
    errors: list[str] = []
    frame = pd.read_csv(dataset_path, dtype=str, keep_default_na=False)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    extra = [column for column in frame.columns if column not in REQUIRED_COLUMNS]
    if missing:
        errors.append(f"Missing columns: {missing}")
    if extra:
        errors.append(f"Unexpected columns: {extra}")
    if missing:
        return errors

    if frame["command_id"].duplicated().any():
        errors.append("command_id values must be unique")
    for column in ("command_id", "command_text", "canonical_intent", "validity", "ambiguity_type", "expected_response", "variation_group_id", "variation_type", "source_type", "split"):
        if (frame[column].str.strip() == "").any():
            errors.append(f"{column} must not be empty")

    for column, allowed in (("validity", VALIDITY), ("expected_response", RESPONSES), ("split", SPLITS), ("ambiguity_type", AMBIGUITIES), ("variation_type", VARIATION_TYPES)):
        unknown = sorted(set(frame[column]) - allowed)
        if unknown:
            errors.append(f"Unknown {column} values: {unknown}")

    leaking = frame.groupby("variation_group_id")["split"].nunique()
    bad_groups = sorted(leaking[leaking > 1].index.tolist())
    if bad_groups:
        errors.append(f"Variation groups cross splits: {bad_groups}")

    semantic_columns = [
        "canonical_intent", "device", "action", "parameter_name",
        "parameter_value", "validity", "ambiguity_type", "expected_response",
        "expected_state", "split",
    ]
    inconsistent_groups: list[str] = []
    for group_id, group in frame.groupby("variation_group_id"):
        if any(group[column].nunique() > 1 for column in semantic_columns):
            inconsistent_groups.append(group_id)
    if inconsistent_groups:
        errors.append(f"Variation groups have inconsistent gold labels: {sorted(inconsistent_groups)}")

    with home_path.open(encoding="utf-8") as handle:
        home = json.load(handle)
    devices = _home_index(home)

    for row in frame.to_dict(orient="records"):
        label = row["command_id"]
        validity = row["validity"]
        response = row["expected_response"]
        try:
            expected_state = json.loads(row["expected_state"])
            if not isinstance(expected_state, dict):
                errors.append(f"{label}: expected_state must be a JSON object")
        except json.JSONDecodeError:
            errors.append(f"{label}: expected_state is not valid JSON")
            expected_state = None

        expected_response = "execute" if validity == "valid" else "clarify" if validity == "ambiguous" else "reject"
        if response != expected_response:
            errors.append(f"{label}: {validity} must use response {expected_response}")
        if validity != "valid" and expected_state != {}:
            errors.append(f"{label}: non-valid command must have empty expected_state")
        if validity == "ambiguous" and row["ambiguity_type"] == "none":
            errors.append(f"{label}: ambiguous command needs an ambiguity_type")
        if validity != "ambiguous" and row["ambiguity_type"] != "none":
            errors.append(f"{label}: non-ambiguous command must use ambiguity_type none")

        expected_intent = "ambiguous" if validity == "ambiguous" else "invalid" if validity not in {"valid", "ambiguous"} else row["action"]
        if row["canonical_intent"] != expected_intent:
            errors.append(f"{label}: canonical_intent is inconsistent with validity/action")

        if validity == "malformed" and any(
            row[column] for column in ("device", "action", "parameter_name", "parameter_value")
        ):
            errors.append(f"{label}: malformed command must not contain inferred semantics")

        ambiguity_requirements = {
            "missing_action": ("action", ""),
            "unclear_action": ("action", ""),
            "missing_device": ("device", ""),
            "missing_parameter": ("parameter_value", ""),
        }
        if validity == "ambiguous":
            field, required_value = ambiguity_requirements[row["ambiguity_type"]]
            if row[field] != required_value:
                errors.append(f"{label}: {row['ambiguity_type']} requires empty {field}")

        if validity == "valid":
            candidates = devices.get(row["device"], [])
            if not candidates:
                errors.append(f"{label}: valid device is absent from home configuration")
            elif not any(row["action"] in candidate["supported_actions"] for candidate in candidates):
                errors.append(f"{label}: valid action is unsupported by configured device")
            else:
                rule = next(
                    candidate["supported_actions"][row["action"]]
                    for candidate in candidates
                    if row["action"] in candidate["supported_actions"]
                )
                parameter_error = _parameter_error(
                    rule, row["parameter_name"], row["parameter_value"]
                )
                if parameter_error:
                    errors.append(f"{label}: valid command has {parameter_error}")
                required_delta = _expected_delta(
                    row["action"], rule, row["parameter_value"]
                )
                if expected_state is not None and expected_state != required_delta:
                    errors.append(f"{label}: expected_state does not match action/parameter")
        if validity == "unavailable_device" and row["device"] in devices:
            errors.append(f"{label}: unavailable_device is actually configured")
        if validity == "unsupported_action" and row["device"] in devices:
            if any(row["action"] in candidate["supported_actions"] for candidate in devices[row["device"]]):
                errors.append(f"{label}: unsupported_action is supported in configuration")
        if validity == "invalid_parameter":
            candidates = devices.get(row["device"], [])
            rules = [
                candidate["supported_actions"][row["action"]]
                for candidate in candidates
                if row["action"] in candidate["supported_actions"]
            ]
            if not rules:
                errors.append(f"{label}: invalid_parameter needs a configured device/action")
            elif not any(
                _parameter_error(rule, row["parameter_name"], row["parameter_value"])
                in {"invalid_parameter_type", "invalid_parameter_range"}
                for rule in rules
            ):
                errors.append(f"{label}: invalid_parameter value is valid or structurally missing")

    return errors


def main() -> int:
    errors = validate_dataset()
    if errors:
        print(f"Validation failed with {len(errors)} error(s):")
        for error in errors:
            print(f"- {error}")
        return 1
    frame = pd.read_csv(DEFAULT_DATASET)
    row_count = len(frame)
    group_count = frame["variation_group_id"].nunique()
    print(f"Validation passed: {row_count} pilot rows in {group_count} groups; schema, labels, group-safe splits, states, and configuration are consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

