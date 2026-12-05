"""Post-hoc metrics for three-condition smart-home prediction records.

The evaluator consumes completed runner records. It never invokes inference,
normalization, validation, or simulation. Every metric includes its numerator
and denominator so that small or undefined categories remain visible.
"""

from __future__ import annotations

from collections import defaultdict
import json
from statistics import mean
from typing import Any, Iterable


INVALID_CLASSES = {
    "unavailable_device", "unsupported_action", "invalid_parameter", "malformed"
}


def _metric(name: str, numerator: int | float, denominator: int | float) -> dict[str, Any]:
    return {
        "metric": name,
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _canonical_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().casefold()


def _gold_parameters(record: dict[str, Any]) -> dict[str, Any]:
    name = _canonical_value(record.get("gold_parameter_name"))
    value = record.get("gold_parameter_value")
    return {name: value} if name else {}


def _parameters_match(predicted: Any, gold: dict[str, Any]) -> bool:
    if not isinstance(predicted, dict) or set(predicted) != set(gold):
        return False
    return all(_canonical_value(predicted[key]) == _canonical_value(gold[key]) for key in gold)


def _field_prf(records: list[dict[str, Any]], predicted_key: str, gold_key: str, prefix: str) -> list[dict[str, Any]]:
    correct = sum(
        bool(_canonical_value(row.get(predicted_key)))
        and _canonical_value(row.get(predicted_key)) == _canonical_value(row.get(gold_key))
        for row in records
    )
    predicted = sum(bool(_canonical_value(row.get(predicted_key))) for row in records)
    gold = sum(bool(_canonical_value(row.get(gold_key))) for row in records)
    precision = correct / predicted if predicted else None
    recall = correct / gold if gold else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return [
        _metric(f"{prefix}_precision", correct, predicted),
        _metric(f"{prefix}_recall", correct, gold),
        {"metric": f"{prefix}_f1", "numerator": None, "denominator": None, "value": f1},
    ]


def _intent_prf(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score semantic actions, not administrative `invalid`/`ambiguous` labels."""
    prepared = []
    for row in records:
        gold_intent = row.get("gold_action") or row.get("gold_intent")
        if _canonical_value(gold_intent) in {"invalid", "ambiguous"}:
            gold_intent = ""
        prepared.append({**row, "_gold_semantic_intent": gold_intent})
    return _field_prf(
        prepared, "predicted_intent", "_gold_semantic_intent", "intent"
    )


def _parameter_prf(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    correct = predicted = gold = 0
    for row in records:
        predicted_parameters = row.get("predicted_parameters")
        predicted_parameters = predicted_parameters if isinstance(predicted_parameters, dict) else {}
        gold_parameters = _gold_parameters(row)
        predicted += len(predicted_parameters)
        gold += len(gold_parameters)
        correct += sum(
            key in gold_parameters
            and _canonical_value(value) == _canonical_value(gold_parameters[key])
            for key, value in predicted_parameters.items()
        )
    precision = correct / predicted if predicted else None
    recall = correct / gold if gold else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return [
        _metric("parameter_precision", correct, predicted),
        _metric("parameter_recall", correct, gold),
        {"metric": "parameter_f1", "numerator": None, "denominator": None, "value": f1},
    ]


def _predicted_response(record: dict[str, Any]) -> str:
    if record.get("clarification_decision") is True:
        return "clarify"
    if record.get("rejection_decision") is True:
        return "reject"
    if record.get("processing_condition") == "C3_normalized_validated":
        return "execute" if record.get("validity_decision") == "ACCEPT" else "reject"
    return "execute" if record.get("interpretation_decision") == "candidate" else "reject"


def _structured_match(record: dict[str, Any]) -> bool:
    return (
        _canonical_value(record.get("predicted_device")) == _canonical_value(record.get("gold_device"))
        and _canonical_value(record.get("predicted_action")) == _canonical_value(record.get("gold_action"))
        and _parameters_match(record.get("predicted_parameters"), _gold_parameters(record))
    )


def evaluate_group(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(records)
    metrics: list[dict[str, Any]] = []
    metrics.extend(_intent_prf(rows))
    metrics.extend(_field_prf(rows, "predicted_device", "gold_device", "device"))
    metrics.extend(_parameter_prf(rows))

    structured_eligible = [row for row in rows if _canonical_value(row.get("gold_action"))]
    metrics.append(
        _metric(
            "exact_structured_action_match",
            sum(_structured_match(row) for row in structured_eligible),
            len(structured_eligible),
        )
    )

    valid = [row for row in rows if row.get("gold_validity") == "valid"]
    metrics.append(
        _metric(
            "valid_execution_success_rate",
            sum(row.get("execution_outcome", {}).get("success") is True for row in valid),
            len(valid),
        )
    )

    invalid = [row for row in rows if row.get("gold_validity") in INVALID_CLASSES]
    metrics.append(
        _metric(
            "invalid_false_acceptance_rate",
            sum(_predicted_response(row) == "execute" for row in invalid),
            len(invalid),
        )
    )

    rejection_gold = [row for row in rows if row.get("gold_expected_response") == "reject"]
    metrics.append(
        _metric(
            "rejection_accuracy",
            sum(_predicted_response(row) == "reject" for row in rejection_gold),
            len(rejection_gold),
        )
    )

    predicted_clarify = [row for row in rows if _predicted_response(row) == "clarify"]
    gold_clarify = [row for row in rows if row.get("gold_expected_response") == "clarify"]
    correct_clarify = sum(
        _predicted_response(row) == "clarify" and row.get("gold_expected_response") == "clarify"
        for row in rows
    )
    metrics.append(_metric("clarification_precision", correct_clarify, len(predicted_clarify)))
    metrics.append(_metric("clarification_recall", correct_clarify, len(gold_clarify)))

    latencies = [row.get("latency_ns") for row in rows if isinstance(row.get("latency_ns"), (int, float))]
    metrics.append(
        {
            "metric": "mean_latency_ns",
            "numerator": sum(latencies),
            "denominator": len(latencies),
            "value": mean(latencies) if latencies else None,
        }
    )
    return metrics


def _prediction_signature(record: dict[str, Any]) -> tuple[Any, ...]:
    parameters = record.get("predicted_parameters")
    serialized = json.dumps(parameters if isinstance(parameters, dict) else {}, sort_keys=True)
    return (
        record.get("predicted_intent"), record.get("predicted_device"),
        record.get("predicted_action"), serialized, record.get("interpretation_decision"),
    )


def normalization_change_metrics(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        command_id = row.get("command_id")
        condition = row.get("processing_condition")
        if command_id and condition in {"C1_raw", "C2_normalized"}:
            grouped[str(command_id)][str(condition)] = row

    pairs = [pair for pair in grouped.values() if {"C1_raw", "C2_normalized"} <= set(pair)]
    normalized_pairs = [pair for pair in pairs if pair["C2_normalized"].get("normalization_applied") is True]
    changed = sum(
        _prediction_signature(pair["C1_raw"]) != _prediction_signature(pair["C2_normalized"])
        for pair in normalized_pairs
    )
    harmful = sum(
        _structured_match(pair["C1_raw"])
        and not _structured_match(pair["C2_normalized"])
        for pair in normalized_pairs
    )
    return [
        _metric("normalization_prediction_change_rate", changed, len(normalized_pairs)),
        _metric("normalization_induced_meaning_error_rate", harmful, len(normalized_pairs)),
    ]


def evaluate(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition[str(row.get("processing_condition"))].append(row)

    condition_results: dict[str, Any] = {}
    for condition, condition_rows in sorted(by_condition.items()):
        validity_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        variation_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in condition_rows:
            validity_groups[str(row.get("gold_validity"))].append(row)
            variation_groups[str(row.get("variation_type"))].append(row)
        condition_results[condition] = {
            "overall": evaluate_group(condition_rows),
            "by_validity": {
                key: evaluate_group(group) for key, group in sorted(validity_groups.items())
            },
            "by_variation_type": {
                key: evaluate_group(group) for key, group in sorted(variation_groups.items())
            },
        }

    return {
        "record_count": len(rows),
        "conditions": condition_results,
        "normalization": normalization_change_metrics(rows),
    }

