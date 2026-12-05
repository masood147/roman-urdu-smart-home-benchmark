"""Run the pre-existing zero-shot classifier prompt on the frozen robustness set."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import run_v1_2_diverse_llms as benchmark


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
PROTOCOL = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/protocol.json"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_cross_model_zero_shot"
PLAN = OUTPUT / "run_plan.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows: list[dict[str, str]], predictions: list[dict[str, object]]) -> dict[str, object]:
    n = len(rows)
    action_correct = sum(r["action"] == p["predicted_action"] for r, p in zip(rows, predictions))
    validity_correct = sum(r["validity"] == p["predicted_validity"] for r, p in zip(rows, predictions))
    joint = sum(
        r["action"] == p["predicted_action"] and r["validity"] == p["predicted_validity"]
        for r, p in zip(rows, predictions)
    )
    predicted_exec = sum(p["predicted_validity"] == "valid" for p in predictions)
    correct_exec = sum(
        p["predicted_validity"] == "valid" and r["validity"] == "valid" and r["action"] == p["predicted_action"]
        for r, p in zip(rows, predictions)
    )
    unsafe_proxy = sum(
        p["predicted_validity"] == "valid" and (r["validity"] != "valid" or r["action"] != p["predicted_action"])
        for r, p in zip(rows, predictions)
    )
    return {
        "commands": n,
        "action_accuracy": action_correct / n,
        "validity_accuracy": validity_correct / n,
        "action_validity_joint_accuracy": joint / n,
        "parse_success_rate": sum(p["parse_status"] == "ok" for p in predictions) / n,
        "predicted_executions": predicted_exec,
        "correct_execution_proxy": correct_exec,
        "unsafe_execution_proxy": unsafe_proxy,
        "execution_precision_proxy": correct_exec / predicted_exec if predicted_exec else None,
        "mean_latency_ms": sum(int(p["latency_ms"]) for p in predictions) / n,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 450:
        raise RuntimeError("Expected frozen 450-command diagnostic")
    model_rows = [{**r, "command_id": r["diagnostic_id"]} for r in rows]
    models = {name: str(path) for name, path in benchmark.MODELS.items()}
    for path in benchmark.MODELS.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    plan = {
        "run_id": "validation-robustness-v1-cross-model-zero-shot",
        "status": "frozen_pre_inference",
        "diagnostic_sha256": digest(DATA),
        "protocol_sha256": digest(PROTOCOL),
        "prompt_sha256": hashlib.sha256(benchmark.PROMPT.encode()).hexdigest(),
        "schema_sha256": hashlib.sha256(json.dumps(benchmark.SCHEMA, sort_keys=True).encode()).hexdigest(),
        "models": {name: {"path": path, "sha256": digest(Path(path))} for name, path in models.items()},
        "inference": {"temperature": 0, "top_p": 1, "seed": 2026, "max_tokens": 64},
        "task_scope": "zero-shot action and validity classification; not full slot grounding",
        "protected_test_read": False,
        "post_outcome_prompt_or_model_tuning_prohibited": True,
    }
    if PLAN.exists() and json.loads(PLAN.read_text(encoding="utf-8")) != plan:
        raise PermissionError("Existing frozen plan differs")
    PLAN.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    benchmark.OUTPUT = OUTPUT
    results: dict[str, object] = {}
    for name, path in benchmark.MODELS.items():
        predictions, prediction_path = benchmark.run_model(name, path, model_rows)
        by_condition: dict[str, object] = {}
        for condition in sorted({r["condition"] for r in rows}):
            indices = [i for i, r in enumerate(rows) if r["condition"] == condition]
            by_condition[condition] = metrics([rows[i] for i in indices], [predictions[i] for i in indices])
        results[name] = {
            "overall": metrics(rows, predictions),
            "by_condition": by_condition,
            "weights_sha256": digest(path),
            "predictions_sha256": digest(prediction_path),
        }
        print(name, json.dumps(results[name]["overall"]), flush=True)

    summary = {
        "scope": "frozen paired validation robustness cross-model zero-shot comparison",
        "commands": 450,
        "pairs": 75,
        "protected_test_read": False,
        "metric_guardrail": "Unsafe execution is an action+validity proxy because this classifier does not predict grounded device/location slots.",
        "models": results,
    }
    summary_path = OUTPUT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "run_plan_sha256": digest(PLAN),
        "summary_sha256": digest(summary_path),
        "runner_sha256": digest(Path(__file__)),
        "prediction_hashes": {name: value["predictions_sha256"] for name, value in results.items()},
    }
    (OUTPUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
