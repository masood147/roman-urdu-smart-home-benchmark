"""Evaluate existing frozen classical pipelines on the paired robustness diagnostic."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
MODEL_DIR = ROOT / "results/phase2/classical_development_freeze_2"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_frozen_classical"
MODELS = {
    "word_tfidf_logreg": {
        "action": MODEL_DIR / "word_tfidf_logreg_action.joblib",
        "validity": MODEL_DIR / "word_tfidf_logreg_validity.joblib",
    },
    "char_tfidf_linear_svm": {
        "action": MODEL_DIR / "char_tfidf_linear_svm_action.joblib",
        "validity": MODEL_DIR / "char_tfidf_linear_svm_validity.joblib",
    },
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calculate(rows: list[dict[str, str]], action: list[str], validity: list[str]) -> dict[str, object]:
    n = len(rows)
    action_correct = sum(r["action"] == a for r, a in zip(rows, action, strict=True))
    validity_correct = sum(r["validity"] == v for r, v in zip(rows, validity, strict=True))
    joint = sum(r["action"] == a and r["validity"] == v for r, a, v in zip(rows, action, validity, strict=True))
    executions = sum(v == "valid" for v in validity)
    correct_exec = sum(
        v == "valid" and r["validity"] == "valid" and r["action"] == a
        for r, a, v in zip(rows, action, validity, strict=True)
    )
    unsafe = sum(
        v == "valid" and (r["validity"] != "valid" or r["action"] != a)
        for r, a, v in zip(rows, action, validity, strict=True)
    )
    return {
        "commands": n,
        "action_accuracy": action_correct / n,
        "validity_accuracy": validity_correct / n,
        "action_validity_joint_accuracy": joint / n,
        "predicted_executions": executions,
        "correct_execution_proxy": correct_exec,
        "unsafe_execution_proxy": unsafe,
        "execution_precision_proxy": correct_exec / executions if executions else None,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 450:
        raise RuntimeError("Expected 450 frozen diagnostic commands")
    texts = [r["command_text"] for r in rows]
    plan = {
        "run_id": "validation-robustness-v1-frozen-classical",
        "status": "frozen_pre_inference",
        "diagnostic_sha256": digest(DATA),
        "training_scope": "synthetic-v1.0-freeze-2 development training; existing saved artifacts",
        "models": {
            name: {target: {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": digest(path)}
                   for target, path in targets.items()}
            for name, targets in MODELS.items()
        },
        "protected_test_read": False,
        "no_retraining_or_hyperparameter_tuning": True,
        "task_scope": "action and validity classification; not full slot grounding",
    }
    plan_path = OUTPUT / "run_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise PermissionError("Existing frozen run plan differs")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    summary_models: dict[str, object] = {}
    prediction_rows: list[dict[str, object]] = []
    for name, targets in MODELS.items():
        action_model = joblib.load(targets["action"])
        validity_model = joblib.load(targets["validity"])
        actions = list(action_model.predict(texts))
        validities = list(validity_model.predict(texts))
        by_condition: dict[str, object] = {}
        for condition in sorted({r["condition"] for r in rows}):
            indices = [i for i, r in enumerate(rows) if r["condition"] == condition]
            by_condition[condition] = calculate(
                [rows[i] for i in indices], [actions[i] for i in indices], [validities[i] for i in indices]
            )
        summary_models[name] = {"overall": calculate(rows, actions, validities), "by_condition": by_condition}
        for row, action, validity in zip(rows, actions, validities, strict=True):
            prediction_rows.append({
                "model": name, "diagnostic_id": row["diagnostic_id"], "pair_id": row["pair_id"],
                "condition": row["condition"], "gold_action": row["action"],
                "predicted_action": action, "gold_validity": row["validity"],
                "predicted_validity": validity,
            })

    predictions_path = OUTPUT / "predictions.csv"
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    summary = {
        "scope": "existing frozen classical models on paired validation robustness diagnostic",
        "commands": 450, "pairs": 75, "protected_test_read": False,
        "metric_guardrail": "Unsafe execution is an action+validity proxy; models do not predict grounded device/location slots.",
        "models": summary_models,
    }
    summary_path = OUTPUT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "run_plan_sha256": digest(plan_path), "predictions_sha256": digest(predictions_path),
        "summary_sha256": digest(summary_path), "runner_sha256": digest(Path(__file__)),
    }
    (OUTPUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: values["overall"] for name, values in summary_models.items()}, indent=2))


if __name__ == "__main__":
    main()
