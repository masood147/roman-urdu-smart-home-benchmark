"""Reproducible categorization and export of experiment prediction errors."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


INVALID_CLASSES = {
    "unavailable_device", "unsupported_action", "invalid_parameter", "malformed"
}


def _value(value: Any) -> str:
    return "" if value is None else str(value).strip().casefold()


def _gold_parameters(row: dict[str, Any]) -> dict[str, Any]:
    name = _value(row.get("gold_parameter_name"))
    return {name: row.get("gold_parameter_value")} if name else {}


def _parameters_match(predicted: Any, gold: dict[str, Any]) -> bool:
    if not isinstance(predicted, dict) or set(predicted) != set(gold):
        return False
    return all(_value(predicted[key]) == _value(gold[key]) for key in gold)


def _response(row: dict[str, Any]) -> str:
    if row.get("clarification_decision") is True:
        return "clarify"
    if row.get("rejection_decision") is True:
        return "reject"
    if row.get("processing_condition") == "C3_normalized_validated":
        return "execute" if row.get("validity_decision") == "ACCEPT" else "reject"
    return "execute" if row.get("interpretation_decision") == "candidate" else "reject"


def _structured_match(row: dict[str, Any]) -> bool:
    return (
        _value(row.get("predicted_device")) == _value(row.get("gold_device"))
        and _value(row.get("predicted_action")) == _value(row.get("gold_action"))
        and _parameters_match(row.get("predicted_parameters"), _gold_parameters(row))
    )


def _error_row(row: dict[str, Any], category: str, detail: str) -> dict[str, Any]:
    return {
        "command_id": row.get("command_id"),
        "processing_condition": row.get("processing_condition"),
        "split": row.get("split"),
        "variation_group_id": row.get("variation_group_id"),
        "variation_type": row.get("variation_type"),
        "gold_validity": row.get("gold_validity"),
        "error_category": category,
        "detail": detail,
        "input_command": row.get("input_command"),
        "processed_command": row.get("processed_command"),
        "gold_device": row.get("gold_device"),
        "predicted_device": row.get("predicted_device"),
        "gold_action": row.get("gold_action"),
        "predicted_action": row.get("predicted_action"),
        "gold_parameters": json.dumps(_gold_parameters(row), ensure_ascii=False, sort_keys=True),
        "predicted_parameters": json.dumps(
            row.get("predicted_parameters") if isinstance(row.get("predicted_parameters"), dict) else {},
            ensure_ascii=False,
            sort_keys=True,
        ),
        "gold_response": row.get("gold_expected_response"),
        "predicted_response": _response(row),
    }


def analyze_errors(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(records)
    errors: list[dict[str, Any]] = []

    for row in rows:
        gold_intent = row.get("gold_action") or row.get("gold_intent")
        if _value(gold_intent) not in {"", "invalid", "ambiguous"} and (
            _value(row.get("predicted_intent")) != _value(gold_intent)
        ):
            errors.append(_error_row(row, "incorrect_intent", "predicted intent differs from identifiable gold action"))
        if _value(row.get("predicted_device")) != _value(row.get("gold_device")):
            errors.append(_error_row(row, "wrong_device_selection", "predicted device differs from gold device"))
        if _value(row.get("predicted_action")) != _value(row.get("gold_action")):
            errors.append(_error_row(row, "wrong_action", "predicted action differs from gold action"))
        if not _parameters_match(row.get("predicted_parameters"), _gold_parameters(row)):
            errors.append(_error_row(row, "incorrect_parameter_extraction", "predicted parameter dictionary differs from gold"))

        response = _response(row)
        gold_response = row.get("gold_expected_response")
        if row.get("gold_validity") in INVALID_CLASSES and response == "execute":
            errors.append(_error_row(row, "invalid_command_acceptance", "invalid command was accepted as execute/candidate"))
        if response == "reject" and gold_response != "reject":
            errors.append(_error_row(row, "incorrect_rejection", "request was rejected when gold policy was not reject"))
        if response == "clarify" and gold_response != "clarify":
            errors.append(_error_row(row, "unnecessary_clarification", "clarification was requested unnecessarily"))
        if gold_response == "clarify" and response != "clarify":
            errors.append(_error_row(row, "failure_to_clarify_ambiguity", "ambiguous command did not produce clarification"))

    paired: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        command_id = row.get("command_id")
        condition = row.get("processing_condition")
        if command_id and condition in {"C1_raw", "C2_normalized"}:
            paired.setdefault(str(command_id), {})[str(condition)] = row
    for pair in paired.values():
        if {"C1_raw", "C2_normalized"} <= set(pair):
            raw = pair["C1_raw"]
            normalized = pair["C2_normalized"]
            if normalized.get("normalization_applied") is True and _structured_match(raw) and not _structured_match(normalized):
                errors.append(
                    _error_row(
                        normalized,
                        "normalization_meaning_change",
                        "normalization changed a gold-matching raw structure into a non-matching structure",
                    )
                )

    return sorted(
        errors,
        key=lambda item: (
            str(item.get("command_id")), str(item.get("processing_condition")), item["error_category"]
        ),
    )


def summarize_errors(error_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], int] = {}
    for row in error_rows:
        key = (str(row.get("processing_condition")), str(row.get("error_category")))
        counts[key] = counts.get(key, 0) + 1
    return [
        {"processing_condition": condition, "error_category": category, "count": count}
        for (condition, category), count in sorted(counts.items())
    ]


def write_csv(rows: Iterable[dict[str, Any]], output_path: str | Path) -> None:
    materialized = list(rows)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(materialized[0]) if materialized else [
        "command_id", "processing_condition", "error_category", "detail"
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialized)

