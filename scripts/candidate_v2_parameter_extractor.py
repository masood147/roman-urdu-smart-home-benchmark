"""Frozen-candidate-v2 parameter extraction and policy helpers."""

from __future__ import annotations

import re


PARAMETER_ACTIONS = {
    "set_brightness", "set_speed", "set_position", "set_temperature",
    "set_mode", "set_volume", "set_channel",
}


def norm(value: object) -> object:
    raw = str(value).strip().casefold()
    try: return int(raw)
    except ValueError: return raw


def extract_parameter(command_text: str, predicted_action: str) -> object:
    """Extract an open-vocabulary value from text; return empty for no-value actions."""
    if predicted_action not in PARAMETER_ACTIONS:
        return ""
    text = command_text.casefold()
    if predicted_action == "set_mode":
        match = re.search(r"mode\s*([a-z][a-z-]*)", text)
        return match.group(1) if match else ""
    match = re.search(r"[-+]?\d+", text)
    return int(match.group(0)) if match else ""


def policy_label(prediction: dict[str, object], policy: dict[str, object]) -> str:
    device, location, action = prediction["device_type"], prediction["location"], prediction["action"]
    if not device or not location or not action: return "ambiguous"
    if location not in policy["device_locations"].get(device, []): return "unavailable_device"
    if action not in policy["capabilities"].get(device, {}): return "unsupported_action"
    specification = policy["capabilities"][device][action]
    if specification is not None and norm(prediction["parameter_value"]) not in specification["values"]:
        return "invalid_parameter"
    return "valid"


def final_validity(raw_validity: str, policy_prediction: str) -> str:
    return raw_validity if raw_validity in {"ambiguous", "malformed"} else policy_prediction
