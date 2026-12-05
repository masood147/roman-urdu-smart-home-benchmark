"""Frozen HomeBench-inspired prompt and gold-structure utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
HOME_POLICY = ROOT / "config" / "virtual_home_v1_0_candidate.json"
PROTOCOL = ROOT / "config" / "homebench_roman_urdu_protocol_v1_0.json"

DEFAULT_STATES = {
    "light": {"power": "off", "brightness": 50},
    "fan": {"power": "off", "speed": 1},
    "smart_plug": {"power": "off"},
    "curtain": {"position": 0},
    "air_conditioner": {"power": "off", "temperature": 24, "mode": "cool"},
    "heater": {"power": "off", "temperature": 24},
    "television": {"power": "off", "volume": 40, "channel": 1},
    "door_lock": {"lock_state": "locked"},
    "camera": {"power": "off", "recording": False},
    "thermostat": {"temperature": 24},
    "speaker": {"power": "off", "volume": 40, "playback": "paused"},
}


def load_policy() -> dict[str, Any]:
    return json.loads(HOME_POLICY.read_text(encoding="utf-8"))


def installed_devices(policy: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    policy = policy or load_policy()
    devices = []
    for device_type, locations in policy["device_locations"].items():
        for location in locations:
            devices.append({
                "device_id": f"{location}_{device_type}",
                "device_type": device_type,
                "location": location,
                "state": DEFAULT_STATES[device_type],
            })
    return devices


def render_home_context(policy: dict[str, Any] | None = None) -> str:
    policy = policy or load_policy()
    device_lines = [json.dumps(device, sort_keys=True) for device in installed_devices(policy)]
    method_lines = []
    for device_type, methods in policy["capabilities"].items():
        method_lines.append(json.dumps({"device_type": device_type, "methods": methods}, sort_keys=True))
    return "<virtual_home_state>\n" + "\n".join(device_lines) + "\n</virtual_home_state>\n<device_methods>\n" + "\n".join(method_lines) + "\n</device_methods>"


def system_prompt(policy: dict[str, Any] | None = None) -> str:
    context = render_home_context(policy)
    return (
        "You control only the listed virtual smart-home devices. Interpret one Roman Urdu-English command. "
        "Return exactly one JSON object with exactly these fields: device_id, action, parameters, validity, decision, api_call. "
        "validity must be valid, ambiguous, unavailable_device, unsupported_action, invalid_parameter, or malformed. "
        "decision must be execute, clarify, or reject. Execute only a valid uniquely resolved supported request with an allowed parameter. "
        "For execute, api_call must be device_id.action(parameter JSON); otherwise api_call must be null. "
        "Use null for unresolved device_id/action. Do not output Markdown or explanations.\n" + context
    )


def messages(command_text: str, policy: dict[str, Any] | None = None) -> list[dict[str, str]]:
    return [{"role": "system", "content": system_prompt(policy)}, {"role": "user", "content": command_text}]


def _typed_parameter(value: str) -> Any:
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return value


def expected_structure(row: dict[str, str]) -> dict[str, Any]:
    validity = row["validity"]
    decision = row["expected_response"]
    device_id = row["device_id"] or None
    action = row["action"] or None
    parameters: dict[str, Any] = {}
    if row["parameter_name"]:
        parameters[row["parameter_name"]] = _typed_parameter(row["parameter_value"])
    api_call = None
    if decision == "execute":
        if not device_id or not action:
            raise ValueError("Executable gold row lacks device_id or action")
        api_call = f"{device_id}.{action}({json.dumps(parameters, sort_keys=True, separators=(',', ':'))})"
    return {
        "device_id": device_id,
        "action": action,
        "parameters": parameters,
        "validity": validity,
        "decision": decision,
        "api_call": api_call,
    }
