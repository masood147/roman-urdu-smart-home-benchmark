"""Safe, reproducible runner for the three controlled processing conditions."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Iterable

import pandas as pd

from src.command_processor import RawRuleBasedProcessor, StructuredCommandInterpreter
from src.normalizer import RomanUrduNormalizer
from src.simulator import SmartHomeSimulator
from src.validator import DeviceActionValidator


CONDITIONS = ("C1_raw", "C2_normalized", "C3_normalized_validated")
RUNNER_VERSION = "0.1.0"


class ExperimentRunner:
    """Run identical examples through C1, C2, and C3 without real devices."""

    def __init__(
        self,
        home_config: dict[str, Any],
        dataset_version: str = "unspecified",
        experiment_config_version: str = "unspecified",
    ):
        self._home_config = deepcopy(home_config)
        self._dataset_version = dataset_version
        self._experiment_config_version = experiment_config_version
        self._raw = RawRuleBasedProcessor(home_config)
        self._interpreter = StructuredCommandInterpreter(home_config)
        self._normalizer = RomanUrduNormalizer()
        self._validator = DeviceActionValidator(home_config)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentRunner":
        with Path(path).open(encoding="utf-8") as handle:
            return cls(json.load(handle))

    @classmethod
    def from_experiment_config(cls, path: str | Path) -> "ExperimentRunner":
        config_path = Path(path)
        with config_path.open(encoding="utf-8") as handle:
            experiment = json.load(handle)
        project_root = config_path.resolve().parent.parent
        home_path = project_root / experiment["home_config_path"]
        with home_path.open(encoding="utf-8") as handle:
            home = json.load(handle)
        return cls(
            home,
            dataset_version=experiment["dataset_version"],
            experiment_config_version=experiment["config_version"],
        )

    def predict_command(self, command_text: str, condition: str) -> dict[str, Any]:
        """Generate one prediction using command text only (no gold fields)."""
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown condition: {condition}")

        started = perf_counter_ns()
        if condition == "C1_raw":
            interpretation = self._raw.process(command_text)
        else:
            normalized = self._normalizer.normalize(command_text)
            interpretation = self._interpreter.interpret(
                normalized["original_text"],
                normalized["normalized_text"],
                normalized["transformations"],
            )

        validation = None
        if condition == "C3_normalized_validated":
            validation = self._validator.validate(interpretation)

        execution = self._safe_virtual_execution(condition, interpretation, validation)
        elapsed = perf_counter_ns() - started
        return {
            "runner_version": RUNNER_VERSION,
            "dataset_version": self._dataset_version,
            "experiment_config_version": self._experiment_config_version,
            "home_config_version": self._home_config.get("config_version", "unspecified"),
            "normalization_rule_version": "pilot-0.2-train-v1",
            "processing_condition": condition,
            "input_command": command_text,
            "processed_command": interpretation["processed_command"],
            "normalization_applied": interpretation["normalization_applied"],
            "transformations": deepcopy(interpretation["transformations"]),
            "predicted_intent": interpretation["predicted_intent"],
            "predicted_device": interpretation["device_type"],
            "predicted_device_id": interpretation["device_id"],
            "predicted_action": interpretation["action"],
            "predicted_parameters": deepcopy(interpretation["parameters"]),
            "interpretation_status": interpretation["interpretation_status"],
            "interpretation_decision": interpretation["decision"],
            "interpretation_reason": interpretation["reason"],
            "candidate_execution_status": interpretation["candidate_execution_status"],
            "validity_decision": validation["outcome"] if validation else "NOT_CHECKED",
            "validity_reason": validation["reason"] if validation else "not_checked",
            "clarification_decision": (
                validation["outcome"] == "CLARIFY" if validation else interpretation["decision"] == "clarify"
            ),
            "rejection_decision": (
                validation["outcome"] == "REJECT" if validation else interpretation["decision"] == "reject"
            ),
            "execution_outcome": execution,
            "latency_ns": elapsed,
        }

    def run_rows(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        allow_test: bool = False,
    ) -> list[dict[str, Any]]:
        """Predict all conditions, then attach gold fields for later evaluation."""
        records: list[dict[str, Any]] = []
        for source_row in rows:
            row = dict(source_row)
            if row.get("split") == "test" and not allow_test:
                raise PermissionError(
                    "Held-out test processing is locked; freeze the pipeline and pass allow_test=True explicitly"
                )
            # Prediction receives only command text. Gold data remains outside inference.
            predictions = [
                self.predict_command(str(row.get("command_text", "")), condition)
                for condition in CONDITIONS
            ]
            gold = self._gold_fields(row)
            for prediction in predictions:
                records.append({**prediction, **gold})
        return records

    def run_csv(
        self,
        dataset_path: str | Path,
        split: str,
        *,
        allow_test: bool = False,
    ) -> list[dict[str, Any]]:
        frame = pd.read_csv(dataset_path, dtype=str, keep_default_na=False)
        if split not in set(frame["split"]):
            raise ValueError(f"Unknown or empty split: {split}")
        rows = frame[frame["split"] == split].to_dict(orient="records")
        return self.run_rows(rows, allow_test=allow_test)

    @staticmethod
    def save_jsonl(records: Iterable[dict[str, Any]], output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def _safe_virtual_execution(
        self,
        condition: str,
        interpretation: dict[str, Any],
        validation: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if condition == "C3_normalized_validated":
            if validation is None or validation["outcome"] != "ACCEPT":
                return {"attempted": False, "reason": "blocked_by_validity_gate"}
            request = validation["resolved_request"]
        else:
            if interpretation["decision"] != "candidate":
                return {"attempted": False, "reason": "not_an_execution_candidate"}
            if not interpretation.get("device_id") or not interpretation.get("action"):
                return {"attempted": False, "reason": "unresolved_execution_candidate"}
            request = {
                "device_id": interpretation["device_id"],
                "action": interpretation["action"],
                "parameters": interpretation["parameters"],
            }

        # A fresh simulator per example prevents cross-command state leakage.
        simulator = SmartHomeSimulator(self._home_config)
        outcome = simulator.execute(
            request["device_id"], request["action"], request.get("parameters", {})
        )
        return {
            "attempted": True,
            "success": outcome["success"],
            "decision": outcome["decision"],
            "reason": outcome["reason"],
            "state_before": outcome["state_before"],
            "state_after": outcome["state_after"],
        }

    @staticmethod
    def _gold_fields(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "command_id": row.get("command_id"),
            "split": row.get("split"),
            "gold_intent": row.get("canonical_intent"),
            "gold_device": row.get("device"),
            "gold_action": row.get("action"),
            "gold_parameter_name": row.get("parameter_name"),
            "gold_parameter_value": row.get("parameter_value"),
            "gold_validity": row.get("validity"),
            "gold_ambiguity_type": row.get("ambiguity_type"),
            "gold_expected_response": row.get("expected_response"),
            "gold_expected_state": row.get("expected_state"),
            "variation_group_id": row.get("variation_group_id"),
            "variation_type": row.get("variation_type"),
        }

