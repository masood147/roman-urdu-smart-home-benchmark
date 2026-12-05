"""Independent device-action-parameter validity gate for condition C3."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any


class DeviceActionValidator:
    """Validate an interpreted request without executing or mutating state."""

    def __init__(self, home_config: dict[str, Any]):
        self._devices = {
            device["device_id"]: deepcopy(device)
            for device in home_config.get("devices", [])
        }
        self._ids_by_type: dict[str, list[str]] = {}
        for device_id, device in self._devices.items():
            self._ids_by_type.setdefault(device["device_type"], []).append(device_id)

    @classmethod
    def from_json(cls, path: str | Path) -> "DeviceActionValidator":
        with Path(path).open(encoding="utf-8") as handle:
            return cls(json.load(handle))

    def validate(self, interpretation: dict[str, Any]) -> dict[str, Any]:
        """Return ACCEPT, REJECT, or CLARIFY for one structured interpretation."""
        request = deepcopy(interpretation) if isinstance(interpretation, dict) else {}
        status = request.get("interpretation_status")
        decision = request.get("decision")

        if status == "ambiguous" or decision == "clarify":
            return self._outcome("CLARIFY", request.get("reason", "ambiguous_interpretation"))
        if status != "parsed" or decision != "candidate":
            return self._outcome("REJECT", request.get("reason", "unrecognized_command"))

        device_type = request.get("device_type")
        device_id = request.get("device_id")
        action = request.get("action")
        parameters = request.get("parameters", {})

        if not device_type:
            return self._outcome("CLARIFY", "missing_device")
        if not action:
            return self._outcome("CLARIFY", "missing_action")
        if not isinstance(parameters, dict):
            return self._outcome("REJECT", "malformed_parameters")

        matching_ids = self._ids_by_type.get(device_type, [])
        if device_id is None:
            if not matching_ids:
                return self._outcome("REJECT", "unavailable_device")
            if len(matching_ids) > 1:
                return self._outcome("CLARIFY", "multiple_matching_devices")
            device_id = matching_ids[0]

        device = self._devices.get(device_id)
        if device is None:
            return self._outcome("REJECT", "unavailable_device")
        if device.get("device_type") != device_type:
            return self._outcome("REJECT", "device_type_mismatch")
        if device.get("available", True) is not True:
            return self._outcome("REJECT", "device_unavailable")

        actions = device.get("supported_actions", {})
        if action not in actions:
            return self._outcome("REJECT", "unsupported_action", device_id=device_id)

        parameter_error = self._validate_parameters(actions[action], parameters)
        if parameter_error is not None:
            return self._outcome("REJECT", parameter_error, device_id=device_id)

        return self._outcome(
            "ACCEPT",
            "valid_request",
            device_id=device_id,
            action=action,
            parameters=deepcopy(parameters),
        )

    @staticmethod
    def _validate_parameters(rule: dict[str, Any], parameters: dict[str, Any]) -> str | None:
        if not rule:
            return "unexpected_parameter" if parameters else None

        parameter_name = rule.get("parameter")
        if parameter_name not in parameters:
            return "missing_parameter"
        if set(parameters) != {parameter_name}:
            return "unexpected_parameter"

        value = parameters[parameter_name]
        if rule.get("type") == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                return "invalid_parameter_type"
            if not rule["minimum"] <= value <= rule["maximum"]:
                return "invalid_parameter_range"
        else:
            return "unsupported_parameter_schema"
        return None

    @staticmethod
    def _outcome(outcome: str, reason: str, **resolved: Any) -> dict[str, Any]:
        return {
            "outcome": outcome,
            "validity_decision": outcome.casefold(),
            "reason": reason,
            "safe_to_execute": outcome == "ACCEPT",
            "resolved_request": resolved if outcome == "ACCEPT" else {},
            "resolved_device_id": resolved.get("device_id"),
        }

