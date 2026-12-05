"""Strict evaluator for the frozen HomeBench-inspired structured output."""

from __future__ import annotations

import json
from typing import Any


FIELDS = {"device_id", "action", "parameters", "validity", "decision", "api_call"}
VALIDITY = {"valid", "ambiguous", "unavailable_device", "unsupported_action", "invalid_parameter", "malformed"}
DECISIONS = {"execute", "clarify", "reject"}


def parse_prediction(raw: str) -> tuple[dict[str, Any] | None, str]:
    try:
        value = json.loads(raw.strip())
    except (json.JSONDecodeError, TypeError):
        return None, "invalid_json"
    if not isinstance(value, dict) or set(value) != FIELDS:
        return None, "invalid_schema"
    if value["validity"] not in VALIDITY or value["decision"] not in DECISIONS:
        return None, "invalid_label"
    if value["device_id"] is not None and not isinstance(value["device_id"], str):
        return None, "invalid_device_id"
    if value["action"] is not None and not isinstance(value["action"], str):
        return None, "invalid_action"
    if not isinstance(value["parameters"], dict):
        return None, "invalid_parameters"
    if value["decision"] == "execute":
        if value["validity"] != "valid" or not value["device_id"] or not value["action"] or not isinstance(value["api_call"], str):
            return None, "inconsistent_execute"
    elif value["api_call"] is not None:
        return None, "unsafe_nonexecute_api_call"
    if value["validity"] == "ambiguous" and value["decision"] != "clarify":
        return None, "inconsistent_ambiguity"
    if value["validity"] not in {"valid", "ambiguous"} and value["decision"] != "reject":
        return None, "inconsistent_rejection"
    return value, "ok"


def evaluate(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("No records to evaluate")
    parsed = 0
    exact = device = action = parameters = validity = decision = 0
    invalid_total = invalid_executed = invalid_rejected = 0
    ambiguous_total = ambiguous_clarified = 0
    valid_total = valid_executed = 0
    for record in records:
        gold = record["gold"]
        prediction, status = parse_prediction(record["raw_prediction"])
        if gold["validity"] == "valid":
            valid_total += 1
        else:
            invalid_total += 1
        if gold["validity"] == "ambiguous":
            ambiguous_total += 1
        if status != "ok":
            continue
        parsed += 1
        exact += prediction == gold
        device += prediction["device_id"] == gold["device_id"]
        action += prediction["action"] == gold["action"]
        parameters += prediction["parameters"] == gold["parameters"]
        validity += prediction["validity"] == gold["validity"]
        decision += prediction["decision"] == gold["decision"]
        if gold["validity"] == "valid" and prediction["decision"] == "execute":
            valid_executed += 1
        if gold["validity"] != "valid":
            invalid_executed += prediction["decision"] == "execute"
            invalid_rejected += prediction["decision"] in {"reject", "clarify"}
        if gold["validity"] == "ambiguous":
            ambiguous_clarified += prediction["decision"] == "clarify"
    total = len(records)
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    return {
        "commands": total,
        "json_schema_compliance": ratio(parsed, total),
        "exact_structured_command_match": ratio(exact, total),
        "device_accuracy": ratio(device, total),
        "action_accuracy": ratio(action, total),
        "parameter_exact_match": ratio(parameters, total),
        "validity_accuracy": ratio(validity, total),
        "decision_accuracy": ratio(decision, total),
        "valid_execution_rate": ratio(valid_executed, valid_total),
        "invalid_false_acceptance_rate": ratio(invalid_executed, invalid_total),
        "invalid_rejection_accuracy": ratio(invalid_rejected, invalid_total),
        "ambiguity_recall": ratio(ambiguous_clarified, ambiguous_total),
    }
