"""Compute class-balanced secondary metrics for all classifier predictions."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
CLASSICAL = ROOT / "results/phase2/validation_robustness_v1_frozen_classical/predictions.csv"
ABLATION = ROOT / "results/phase2/validation_robustness_v1_char_svm_training_ablation/predictions.csv"
LLM_DIR = ROOT / "results/phase2/validation_robustness_v1_cross_model_zero_shot"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_class_balanced_metrics"
LLMS = ("qwen2.5-0.5b", "llama3.2-1b", "qwen2.5-3b", "llama3.2-3b")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification_metrics(gold: list[str], predicted: list[str]) -> dict[str, object]:
    labels = sorted(set(gold) | set(predicted))
    per_class = {}
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted, strict=True))
        support = sum(g == label for g in gold)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label or "<empty>"] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    return {
        "accuracy": sum(g == p for g, p in zip(gold, predicted, strict=True)) / len(gold),
        "macro_precision": sum(v["precision"] for v in per_class.values()) / len(per_class),
        "macro_recall_balanced_accuracy": sum(v["recall"] for v in per_class.values()) / len(per_class),
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(per_class),
        "per_class": per_class,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    order = [r["diagnostic_id"] for r in rows]
    predictions: dict[str, dict[str, tuple[str, str]]] = {}
    with CLASSICAL.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            predictions.setdefault(row["model"], {})[row["diagnostic_id"]] = (row["predicted_action"], row["predicted_validity"])
    with ABLATION.open(encoding="utf-8", newline="") as handle:
        ablation = {r["diagnostic_id"]: r for r in csv.DictReader(handle)}
    predictions["char_svm_standard_11"] = {
        command_id: (ablation[command_id]["standard_11_variants_action"], ablation[command_id]["standard_11_variants_validity"])
        for command_id in order
    }
    for model in LLMS:
        path = LLM_DIR / model / "predictions.jsonl"
        predictions[model] = {x["command_id"]: (x["predicted_action"], x["predicted_validity"])
                              for x in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    gold_action = [r["action"] for r in rows]; gold_validity = [r["validity"] for r in rows]
    results = {}
    for model, values in predictions.items():
        action = [values[i][0] for i in order]; validity = [values[i][1] for i in order]
        results[model] = {
            "action": classification_metrics(gold_action, action),
            "validity": classification_metrics(gold_validity, validity),
            "joint_accuracy": sum(a == ga and v == gv for a, v, ga, gv in zip(action, validity, gold_action, gold_validity, strict=True)) / 450,
        }
    report = {"scope": "class-balanced secondary metrics on the frozen 450-command robustness diagnostic",
              "protected_test_read": False, "models": results}
    report_path = OUTPUT / "balanced_metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "balanced_metrics.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["model", "action_accuracy", "action_macro_f1", "validity_accuracy", "validity_balanced_accuracy", "validity_macro_f1", "joint_accuracy"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for model, value in results.items():
            writer.writerow({"model": model, "action_accuracy": value["action"]["accuracy"],
                             "action_macro_f1": value["action"]["macro_f1"],
                             "validity_accuracy": value["validity"]["accuracy"],
                             "validity_balanced_accuracy": value["validity"]["macro_recall_balanced_accuracy"],
                             "validity_macro_f1": value["validity"]["macro_f1"],
                             "joint_accuracy": value["joint_accuracy"]})
    manifest = {"diagnostic_sha256": digest(DATA), "classical_predictions_sha256": digest(CLASSICAL),
                "ablation_predictions_sha256": digest(ABLATION),
                "llm_prediction_hashes": {m: digest(LLM_DIR / m / "predictions.jsonl") for m in LLMS},
                "report_sha256": digest(report_path), "table_sha256": digest(table_path),
                "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({m: {"action_macro_f1": v["action"]["macro_f1"], "validity_balanced_accuracy": v["validity"]["macro_recall_balanced_accuracy"], "validity_macro_f1": v["validity"]["macro_f1"], "joint_accuracy": v["joint_accuracy"]} for m, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
