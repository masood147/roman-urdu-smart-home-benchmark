"""Configuration-driven virtual smart-home simulator.

This module receives already structured device/action requests. It does not parse
language and never reads gold labels from the research dataset.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Raised when a virtual-home configuration is internally inconsistent."""


class SmartHomeSimulator:
    """Maintain isolated virtual device state and safely execute valid actions."""

    def __init__(self, config: dict[str, Any]):
        self._config = deepcopy(config)
        self._devices = self._validate_and_index(self._config)
        self._initial_states = {
            device_id: deepcopy(device["initial_state"])
            for device_id, device in self._devices.items()
        }
        self._states = deepcopy(self._initial_states)

    @classmethod
    def from_json(cls, path: str | Path) -> "SmartHomeSimulator":
        with Path(path).open(encoding="utf-8") as handle:
            return cls(json.load(handle))

    @staticmethod
    def _validate_and_index(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
        devices = config.get("devices")
        if not isinstance(devices, list) or not devices:
            raise ConfigurationError("Configuration must contain a non-empty devices list")

        indexed: dict[str, dict[str, Any]] = {}
        required = {"device_id", "device_type", "location", "initial_state", "supported_actions"}
        for position, device in enumerate(devices):
            if not isinstance(device, dict):
                raise ConfigurationError(f"Device at index {position} must be an object")
            missing = sorted(required - set(device))
            if missing:
                raise ConfigurationError(f"Device at index {position} is missing fields: {missing}")
            device_id = device["device_id"]
            if not isinstance(device_id, str) or not device_id.strip():
                raise ConfigurationError(f"Device at index {position} has an invalid device_id")
            if device_id in indexed:
                raise ConfigurationError(f"Duplicate device_id: {device_id}")
            if not isinstance(device["initial_state"], dict):
                raise ConfigurationError(f"{device_id}: initial_state must be an object")
            for field in ("device_type", "location"):
                if not isinstance(device[field], str) or not device[field].strip():
                    raise ConfigurationError(f"{device_id}: {field} must be a non-empty string")
            if "available" in device and not isinstance(device["available"], bool):
                raise ConfigurationError(f"{device_id}: available must be a boolean")
            actions = device["supported_actions"]
            if not isinstance(actions, dict) or not actions:
                raise ConfigurationError(f"{device_id}: supported_actions must be a non-empty object")
            SmartHomeSimulator._validate_action_definitions(device_id, actions)
            SmartHomeSimulator._validate_state_compatibility(
                device_id, device["initial_state"], actions
            )
            indexed[device_id] = deepcopy(device)
        return indexed

    @staticmethod
    def _validate_action_definitions(device_id: str, actions: dict[str, Any]) -> None:
        for action, rule in actions.items():
            if not isinstance(rule, dict):
                raise ConfigurationError(f"{device_id}.{action}: action rule must be an object")
            if not rule:
                continue
            required = {"parameter", "type", "minimum", "maximum"}
            missing = sorted(required - set(rule))
            if missing:
                raise ConfigurationError(f"{device_id}.{action}: parameter rule is missing {missing}")
            if rule["type"] != "integer":
                raise ConfigurationError(f"{device_id}.{action}: only integer parameters are supported in Phase 2")
            if not isinstance(rule["minimum"], int) or not isinstance(rule["maximum"], int):
                raise ConfigurationError(f"{device_id}.{action}: integer bounds must be integers")
            if rule["minimum"] > rule["maximum"]:
                raise ConfigurationError(f"{device_id}.{action}: minimum exceeds maximum")

    @staticmethod
    def _validate_state_compatibility(
        device_id: str,
        initial_state: dict[str, Any],
        actions: dict[str, Any],
    ) -> None:
        fixed_action_fields = {
            "turn_on": ("power", {"on", "off"}),
            "turn_off": ("power", {"on", "off"}),
            "open": ("position", {"open", "closed"}),
            "close": ("position", {"open", "closed"}),
        }
        for action, rule in actions.items():
            if not rule:
                if action not in fixed_action_fields:
                    raise ConfigurationError(
                        f"{device_id}.{action}: simulator has no state transition for this action"
                    )
                field, allowed_values = fixed_action_fields[action]
                if field not in initial_state or initial_state[field] not in allowed_values:
                    raise ConfigurationError(
                        f"{device_id}.{action}: initial_state needs valid {field}"
                    )
                continue

            parameter = rule["parameter"]
            if parameter not in initial_state:
                raise ConfigurationError(
                    f"{device_id}.{action}: parameter {parameter} is absent from initial_state"
                )
            value = initial_state[parameter]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigurationError(
                    f"{device_id}.{action}: initial {parameter} must be an integer"
                )
            if not rule["minimum"] <= value <= rule["maximum"]:
                raise ConfigurationError(
                    f"{device_id}.{action}: initial {parameter} is outside configured range"
                )

    def list_devices(self) -> list[dict[str, str]]:
        return [
            {
                "device_id": device["device_id"],
                "device_type": device["device_type"],
                "location": device["location"],
            }
            for device in self._devices.values()
        ]

    def get_state(self, device_id: str | None = None) -> dict[str, Any]:
        if device_id is None:
            return deepcopy(self._states)
        if device_id not in self._devices:
            raise KeyError(f"Unknown device_id: {device_id}")
        return deepcopy(self._states[device_id])

    def reset(self) -> None:
        self._states = deepcopy(self._initial_states)

    def execute(
        self,
        device_id: str,
        action: str,
        parameters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate and execute one structured request.

        Rejected requests never modify simulator state.
        """
        parameters = {} if parameters is None else parameters
        if not isinstance(parameters, dict):
            return self._rejection(device_id, action, parameters, "malformed_parameters", "parameters must be an object")
        if device_id not in self._devices:
            return self._rejection(device_id, action, parameters, "unavailable_device", "device_id is not configured")

        device = self._devices[device_id]
        actions = device["supported_actions"]
        if action not in actions:
            return self._rejection(device_id, action, parameters, "unsupported_action", "action is not supported by this device")

        rule = actions[action]
        error = self._validate_parameters(rule, parameters)
        if error is not None:
            reason, message = error
            return self._rejection(device_id, action, parameters, reason, message)

        before = deepcopy(self._states[device_id])
        after = deepcopy(before)
        if action == "turn_on":
            after["power"] = "on"
        elif action == "turn_off":
            after["power"] = "off"
        elif action == "open":
            after["position"] = "open"
        elif action == "close":
            after["position"] = "closed"
        else:
            parameter_name = rule["parameter"]
            after[parameter_name] = parameters[parameter_name]

        self._states[device_id] = after
        return {
            "success": True,
            "decision": "executed",
            "reason": "ok",
            "message": "action executed",
            "device_id": device_id,
            "action": action,
            "parameters": deepcopy(parameters),
            "state_before": before,
            "state_after": deepcopy(after),
        }

    @staticmethod
    def _validate_parameters(
        rule: dict[str, Any], parameters: dict[str, Any]
    ) -> tuple[str, str] | None:
        if not rule:
            if parameters:
                return "unexpected_parameter", "this action accepts no parameters"
            return None

        parameter_name = rule["parameter"]
        if set(parameters) != {parameter_name}:
            if parameter_name not in parameters:
                return "missing_parameter", f"required parameter is {parameter_name}"
            return "unexpected_parameter", "request contains unsupported parameters"
        value = parameters[parameter_name]
        if isinstance(value, bool) or not isinstance(value, int):
            return "invalid_parameter_type", f"{parameter_name} must be an integer"
        if not rule["minimum"] <= value <= rule["maximum"]:
            return (
                "invalid_parameter_range",
                f"{parameter_name} must be between {rule['minimum']} and {rule['maximum']}",
            )
        return None

    def _rejection(
        self,
        device_id: str,
        action: str,
        parameters: Any,
        reason: str,
        message: str,
    ) -> dict[str, Any]:
        current_state = deepcopy(self._states.get(device_id))
        return {
            "success": False,
            "decision": "rejected",
            "reason": reason,
            "message": message,
            "device_id": device_id,
            "action": action,
            "parameters": deepcopy(parameters),
            "state_before": current_state,
            "state_after": deepcopy(current_state),
        }

