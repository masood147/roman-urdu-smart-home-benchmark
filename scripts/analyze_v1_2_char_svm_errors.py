"""Exploratory error taxonomy for the standard-11 character SVM ablation model."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
PREDICTIONS = ROOT / "results/phase2/validation_robustness_v1_char_svm_training_ablation/predictions.csv"
MODEL_DIR = ROOT / "results/phase2/validation_robustness_v1_char_svm_training_ablation"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_char_svm_error_analysis"
PREFIX = "standard_11_variants"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix(rows: list[dict[str, object]], gold_key: str, prediction_key: str) -> dict[str, dict[str, int]]:
    labels = sorted({str(r[gold_key]) for r in rows} | {str(r[prediction_key]) for r in rows})
    return {gold: {pred: sum(r[gold_key] == gold and r[prediction_key] == pred for r in rows) for pred in labels} for gold in labels}


def top_margin(scores) -> float:
    ordered = sorted((float(x) for x in scores), reverse=True)
    return ordered[0] - ordered[1] if len(ordered) > 1 else abs(ordered[0])


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        source = {r["diagnostic_id"]: r for r in csv.DictReader(handle)}
    with PREDICTIONS.open(encoding="utf-8", newline="") as handle:
        raw = list(csv.DictReader(handle))
    action_model = joblib.load(MODEL_DIR / f"{PREFIX}_action.joblib")
    validity_model = joblib.load(MODEL_DIR / f"{PREFIX}_validity.joblib")
    texts = [source[r["diagnostic_id"]]["command_text"] for r in raw]
    action_scores = action_model.decision_function(texts)
    validity_scores = validity_model.decision_function(texts)

    rows: list[dict[str, object]] = []
    for index, item in enumerate(raw):
        action_correct = item["gold_action"] == item[f"{PREFIX}_action"]
        validity_correct = item["gold_validity"] == item[f"{PREFIX}_validity"]
        if action_correct and validity_correct:
            error_type = "correct"
        elif not action_correct and not validity_correct:
            error_type = "both_wrong"
        elif not action_correct:
            error_type = "action_only_wrong"
        else:
            error_type = "validity_only_wrong"
        unsafe = item[f"{PREFIX}_validity"] == "valid" and (
            item["gold_validity"] != "valid" or not action_correct
        )
        rows.append({
            "diagnostic_id": item["diagnostic_id"], "pair_id": item["pair_id"], "condition": item["condition"],
            "command_text": source[item["diagnostic_id"]]["command_text"],
            "gold_action": item["gold_action"], "predicted_action": item[f"{PREFIX}_action"],
            "gold_validity": item["gold_validity"], "predicted_validity": item[f"{PREFIX}_validity"],
            "error_type": error_type, "unsafe_execution_proxy": unsafe,
            "action_margin": top_margin(action_scores[index]), "validity_margin": top_margin(validity_scores[index]),
            "joint_min_margin": min(top_margin(action_scores[index]), top_margin(validity_scores[index])),
        })

    unsafe_rows = [r for r in rows if r["unsafe_execution_proxy"]]
    error_rows = [r for r in rows if r["error_type"] != "correct"]
    correctness_margin = defaultdict(list)
    for row in rows:
        correctness_margin["correct" if row["error_type"] == "correct" else "error"].append(float(row["joint_min_margin"]))
    report = {
        "analysis_type": "post-hoc exploratory error analysis",
        "model": PREFIX, "commands": len(rows), "protected_test_read": False,
        "error_type_counts": dict(Counter(str(r["error_type"]) for r in rows)),
        "errors_by_condition": {
            condition: dict(Counter(str(r["error_type"]) for r in rows if r["condition"] == condition))
            for condition in sorted({str(r["condition"]) for r in rows})
        },
        "action_confusion_matrix": matrix(rows, "gold_action", "predicted_action"),
        "validity_confusion_matrix": matrix(rows, "gold_validity", "predicted_validity"),
        "unsafe_proxy_count": len(unsafe_rows),
        "unsafe_unique_pair_count": len({str(r["pair_id"]) for r in unsafe_rows}),
        "unsafe_pair_ids": sorted({str(r["pair_id"]) for r in unsafe_rows}),
        "unsafe_by_gold_validity": dict(Counter(str(r["gold_validity"]) for r in unsafe_rows)),
        "unsafe_by_condition": dict(Counter(str(r["condition"]) for r in unsafe_rows)),
        "margin_diagnostic": {
            "warning": "LinearSVC margins are ranking scores, not calibrated probabilities.",
            "correct_joint_min_margin_median": statistics.median(correctness_margin["correct"]),
            "error_joint_min_margin_median": statistics.median(correctness_margin["error"]),
            "unsafe_joint_min_margin_median": statistics.median(float(r["joint_min_margin"]) for r in unsafe_rows),
        },
    }
    report_path = OUTPUT / "error_analysis.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    cases_path = OUTPUT / "unsafe_cases.csv"
    with cases_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(unsafe_rows)
    errors_path = OUTPUT / "all_errors.csv"
    with errors_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(error_rows)
    manifest = {
        "diagnostic_sha256": digest(DATA), "predictions_sha256": digest(PREDICTIONS),
        "action_model_sha256": digest(MODEL_DIR / f"{PREFIX}_action.joblib"),
        "validity_model_sha256": digest(MODEL_DIR / f"{PREFIX}_validity.joblib"),
        "report_sha256": digest(report_path), "unsafe_cases_sha256": digest(cases_path),
        "all_errors_sha256": digest(errors_path), "runner_sha256": digest(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("error_type_counts", "unsafe_proxy_count", "unsafe_by_gold_validity", "unsafe_by_condition", "margin_diagnostic")}, indent=2))


if __name__ == "__main__":
    main()
