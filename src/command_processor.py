"""Transparent raw-command baseline for Roman Urdu–English commands.

The baseline performs only case-folding and tokenization. It does not correct
spellings, join/split tokens, validate device capabilities, or execute actions.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any


TOKEN_PATTERN = re.compile(r"-?\d+|[a-z]+")

DEVICE_PHRASES = {
    ("air", "conditioner"): "air_conditioner",
    ("smart", "plug"): "smart_plug",
}

DEVICE_TOKENS = {
    "light": "light",
    "fan": "fan",
    "pankha": "fan",
    "plug": "smart_plug",
    "curtain": "curtain",
    "parda": "curtain",
    "ac": "air_conditioner",
    "heater": "heater",
}

LOCATION_PHRASES = {
    ("living", "room"): "living_room",
    ("livingroom",): "living_room",
    ("bedroom",): "bedroom",
    ("bed", "room"): "bedroom",
    ("kitchen",): "kitchen",
    ("drawing", "room"): "drawing_room",
}

VAGUE_ACTION_TOKENS = {"change", "adjust"}
PARAMETER_STOP_WORDS = {
    "kar", "do", "karo", "krdo", "kro", "set", "ki", "ko", "ka",
    "please", "dein", "dain",
}


class StructuredCommandInterpreter:
    """Interpret processed text while retaining auditable preprocessing metadata.

    The caller controls preprocessing. C1 passes the original text unchanged;
    C2 and C3 will pass deterministic normalized text and transformation records.
    Gold labels and expected outcomes are never accepted by this interface.
    """

    def __init__(self, home_config: dict[str, Any]):
        self._home_config = deepcopy(home_config)
        self._device_ids_by_type: dict[str, list[str]] = defaultdict(list)
        self._device_ids_by_location_and_type: dict[tuple[str, str], list[str]] = defaultdict(list)
        for device in home_config.get("devices", []):
            self._device_ids_by_type[device["device_type"]].append(device["device_id"])
            self._device_ids_by_location_and_type[(device["location"], device["device_type"])].append(device["device_id"])

    @classmethod
    def from_json(cls, path: str | Path) -> "RawRuleBasedProcessor":
        with Path(path).open(encoding="utf-8") as handle:
            return cls(json.load(handle))

    def interpret(
        self,
        original_command: str,
        processed_command: str | None = None,
        transformations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        original = original_command if isinstance(original_command, str) else ""
        processed = original if processed_command is None else processed_command
        if not isinstance(processed, str):
            processed = ""
        applied_transformations = deepcopy(transformations or [])
        tokens = TOKEN_PATTERN.findall(processed.casefold())
        normalization_applied = processed != original or bool(applied_transformations)
        base = {
            "original_command": original,
            "processed_command": processed,
            "tokens": tokens,
            "preprocessing": ["casefold", "tokenize"],
            "normalization_applied": normalization_applied,
            "transformations": applied_transformations,
            "predicted_intent": None,
            "device_type": None,
            "device_id": None,
            "location": None,
            "action": None,
            "parameters": {},
            "interpretation_status": "unrecognized",
            "decision": "reject",
            "reason": "unrecognized_command",
            "candidate_execution_status": "blocked",
            "validity_decision": "not_checked",
        }
        if not tokens:
            base["reason"] = "empty_or_malformed_input"
            return base

        device_types = self._find_devices(tokens)
        locations = self._find_locations(tokens)
        action_candidates = self._find_actions(tokens, device_types)

        if len(device_types) > 1:
            return self._clarification(base, "multiple_devices", device_types=device_types)
        if len(action_candidates) > 1:
            device_type = next(iter(device_types), None)
            return self._clarification(
                base,
                "conflicting_actions",
                device_type=device_type,
                actions=sorted(action_candidates),
            )
        if len(locations) > 1:
            return self._clarification(base, "multiple_locations", locations=sorted(locations))

        device_type = next(iter(device_types), None)
        action = next(iter(action_candidates), None)
        base["device_type"] = device_type
        base["action"] = action
        base["predicted_intent"] = action
        location = next(iter(locations), None)
        base["location"] = location

        if action in {"set_brightness", "set_speed", "set_temperature"}:
            parameter_name = {
                "set_brightness": "brightness",
                "set_speed": "speed",
                "set_temperature": "temperature",
            }[action]
            value = self._extract_parameter(tokens, parameter_name)
            if value is None:
                return self._clarification(base, "missing_parameter")
            base["parameters"] = {parameter_name: value}

        if action is not None and device_type is None:
            return self._clarification(base, "missing_device")
        if device_type is not None and action is None:
            reason = "unclear_action" if VAGUE_ACTION_TOKENS.intersection(tokens) else "missing_action"
            return self._clarification(base, reason)
        if device_type is None and action is None:
            return base

        device_ids = (
            self._device_ids_by_location_and_type.get((location, device_type), [])
            if location
            else self._device_ids_by_type.get(device_type, [])
        )
        if len(device_ids) == 1:
            base["device_id"] = device_ids[0]
        elif len(device_ids) > 1:
            return self._clarification(base, "multiple_matching_devices")

        base["interpretation_status"] = "parsed"
        base["decision"] = "candidate"
        base["reason"] = "parsed_without_validation"
        base["candidate_execution_status"] = "candidate_for_validation"
        return base

    @staticmethod
    def _find_devices(tokens: list[str]) -> set[str]:
        found: set[str] = set()
        for phrase, device_type in DEVICE_PHRASES.items():
            width = len(phrase)
            if any(tuple(tokens[index:index + width]) == phrase for index in range(len(tokens) - width + 1)):
                found.add(device_type)
        found.update(DEVICE_TOKENS[token] for token in tokens if token in DEVICE_TOKENS)
        return found

    @staticmethod
    def _find_locations(tokens: list[str]) -> set[str]:
        found: set[str] = set()
        for phrase, location in LOCATION_PHRASES.items():
            width = len(phrase)
            if any(tuple(tokens[index:index + width]) == phrase for index in range(len(tokens) - width + 1)):
                found.add(location)
        return found

    @staticmethod
    def _find_actions(tokens: list[str], device_types: set[str]) -> set[str]:
        token_set = set(tokens)
        actions: set[str] = set()
        if "temperature" in token_set:
            actions.add("set_temperature")
        if "brightness" in token_set or "dim" in token_set:
            actions.add("set_brightness")
        if "speed" in token_set:
            actions.add("set_speed")

        curtain_only = device_types == {"curtain"}
        if token_set.intersection({"open", "kholo", "khol"}):
            actions.add("open")
        if curtain_only and token_set.intersection({"close", "band"}):
            actions.add("close")
        else:
            if token_set.intersection({"on", "chala", "chalao"}):
                actions.add("turn_on")
            if token_set.intersection({"off", "band"}):
                actions.add("turn_off")
        return actions

    @staticmethod
    def _extract_parameter(tokens: list[str], parameter_name: str) -> int | str | None:
        try:
            start = tokens.index(parameter_name) + 1
        except ValueError:
            if parameter_name == "brightness" and "dim" in tokens:
                start = tokens.index("dim") + 1
            else:
                return None
        for token in tokens[start:]:
            if token in PARAMETER_STOP_WORDS:
                continue
            if re.fullmatch(r"-?\d+", token):
                return int(token)
            return token
        return None

    @staticmethod
    def _clarification(base: dict[str, Any], reason: str, **details: Any) -> dict[str, Any]:
        base["interpretation_status"] = "ambiguous"
        base["decision"] = "clarify"
        base["reason"] = reason
        base.update(details)
        return base


class RawRuleBasedProcessor(StructuredCommandInterpreter):
    """C1 adapter that always interprets the original command unchanged."""

    def process(self, command_text: str) -> dict[str, Any]:
        return self.interpret(command_text)

