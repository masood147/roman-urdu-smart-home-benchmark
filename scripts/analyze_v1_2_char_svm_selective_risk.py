"""Exploratory selective prediction sweep using uncalibrated LinearSVC margins."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
MODEL_DIR = ROOT / "results/phase2/validation_robustness_v1_char_svm_training_ablation"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_char_svm_selective_risk"
THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def margin(scores) -> float:
    ordered = sorted((float(x) for x in scores), reverse=True)
    return ordered[0] - ordered[1]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    texts = [r["command_text"] for r in rows]
    action_model = joblib.load(MODEL_DIR / "standard_11_variants_action.joblib")
    validity_model = joblib.load(MODEL_DIR / "standard_11_variants_validity.joblib")
    actions = list(action_model.predict(texts)); validities = list(validity_model.predict(texts))
    action_scores = action_model.decision_function(texts); validity_scores = validity_model.decision_function(texts)
    joint_margins = [min(margin(a), margin(v)) for a, v in zip(action_scores, validity_scores, strict=True)]
    results = []
    for threshold in THRESHOLDS:
        selected = [i for i, (v, m) in enumerate(zip(validities, joint_margins, strict=True)) if v == "valid" and m >= threshold]
        correct = sum(rows[i]["validity"] == "valid" and actions[i] == rows[i]["action"] for i in selected)
        unsafe = len(selected) - correct
        results.append({
            "threshold": threshold, "executions": len(selected), "correct_executions": correct,
            "unsafe_executions": unsafe, "execution_precision": correct / len(selected) if selected else None,
            "correct_execution_coverage_of_270_valid_commands": correct / 270,
            "overall_execution_rate": len(selected) / 450,
        })
    frontier = []
    for point in results:
        dominated = any(
            other["correct_executions"] >= point["correct_executions"]
            and other["unsafe_executions"] <= point["unsafe_executions"]
            and (other["correct_executions"] > point["correct_executions"] or other["unsafe_executions"] < point["unsafe_executions"])
            for other in results
        )
        if not dominated:
            frontier.append(point["threshold"])
    report = {
        "analysis_type": "post-hoc exploratory selective-risk sweep",
        "warning": "LinearSVC margins are uncalibrated ranking scores, not probabilities.",
        "model": "standard_11_variants character TF-IDF LinearSVC",
        "protected_test_read": False, "thresholds_evaluated": THRESHOLDS,
        "pareto_frontier_thresholds": frontier, "results": results,
        "confirmation_requirement": "Any chosen threshold must be frozen before independent evaluation.",
    }
    report_path = OUTPUT / "selective_risk.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "selective_risk.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        fields = list(results[0]) + ["pareto_frontier"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in results:
            writer.writerow({**row, "pareto_frontier": row["threshold"] in frontier})
    manifest = {
        "diagnostic_sha256": digest(DATA),
        "action_model_sha256": digest(MODEL_DIR / "standard_11_variants_action.joblib"),
        "validity_model_sha256": digest(MODEL_DIR / "standard_11_variants_validity.joblib"),
        "report_sha256": digest(report_path), "table_sha256": digest(table_path),
        "runner_sha256": digest(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
