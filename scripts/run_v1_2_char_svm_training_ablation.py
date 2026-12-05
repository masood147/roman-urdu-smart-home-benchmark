"""Predefined training-diversity ablation for the character TF-IDF LinearSVC."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
DIAGNOSTIC = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_char_svm_training_ablation"
SEED = 20261127
BOOTSTRAPS = 20000


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=2026)),
    ])


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DEV.open(encoding="utf-8", newline="") as handle:
        development = list(csv.DictReader(handle))
    if any(r["split"] == "test" for r in development):
        raise PermissionError("Development file unexpectedly contains test rows")
    train = [r for r in development if r["split"] == "train"]
    with DIAGNOSTIC.open(encoding="utf-8", newline="") as handle:
        evaluation = list(csv.DictReader(handle))
    subsets = {
        "canonical_only": [r for r in train if r["variation_type"] == "canonical"],
        "colloquial_only": [r for r in train if r["variation_type"] == "split_specific_colloquial_paraphrase"],
        "standard_11_variants": [r for r in train if r["variation_type"] != "split_specific_colloquial_paraphrase"],
        "full_12_variants": list(train),
    }
    expected = {"canonical_only": 350, "colloquial_only": 350, "standard_11_variants": 3850, "full_12_variants": 4200}
    if {k: len(v) for k, v in subsets.items()} != expected:
        raise RuntimeError("Unexpected predefined training subset sizes")
    plan = {
        "run_id": "validation-robustness-v1-char-svm-training-ablation",
        "status": "frozen_pre_training",
        "development_sha256": digest(DEV), "diagnostic_sha256": digest(DIAGNOSTIC),
        "subsets": expected,
        "model": {"features": "character 3-5 TF-IDF", "min_df": 2,
                  "classifier": "LinearSVC", "class_weight": "balanced", "random_state": 2026},
        "targets": ["action", "validity"], "protected_test_read": False,
        "post_outcome_tuning_prohibited": True,
    }
    plan_path = OUTPUT / "run_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise PermissionError("Existing frozen plan differs")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    texts = [r["command_text"] for r in evaluation]
    predictions: dict[str, dict[str, list[str]]] = {}
    results: dict[str, object] = {}
    for subset_name, rows in subsets.items():
        predictions[subset_name] = {}
        for target in ("action", "validity"):
            model = build_model()
            model.fit([r["command_text"] for r in rows], [r[target] for r in rows])
            predictions[subset_name][target] = list(model.predict(texts))
            joblib.dump(model, OUTPUT / f"{subset_name}_{target}.joblib")
        action = predictions[subset_name]["action"]
        validity = predictions[subset_name]["validity"]
        correct = [int(r["action"] == a and r["validity"] == v) for r, a, v in zip(evaluation, action, validity, strict=True)]
        conditions = sorted({r["condition"] for r in evaluation})
        condition_accuracy = {
            condition: sum(correct[i] for i, r in enumerate(evaluation) if r["condition"] == condition) / 75
            for condition in conditions
        }
        executions = sum(v == "valid" for v in validity)
        correct_exec = sum(v == "valid" and r["validity"] == "valid" and r["action"] == a
                           for r, a, v in zip(evaluation, action, validity, strict=True))
        results[subset_name] = {
            "train_commands": len(rows), "joint_accuracy": sum(correct) / 450,
            "condition_accuracy": condition_accuracy,
            "condition_range": max(condition_accuracy.values()) - min(condition_accuracy.values()),
            "predicted_executions": executions, "correct_execution_proxy": correct_exec,
            "unsafe_execution_proxy": executions - correct_exec,
            "execution_precision_proxy": correct_exec / executions if executions else None,
        }

    groups = sorted({r["pair_id"] for r in evaluation})
    indices_by_group = {g: [i for i, r in enumerate(evaluation) if r["pair_id"] == g] for g in groups}
    full = predictions["full_12_variants"]
    full_correct = [int(r["action"] == a and r["validity"] == v) for r, a, v in zip(evaluation, full["action"], full["validity"], strict=True)]
    comparisons: dict[str, object] = {}
    for offset, subset_name in enumerate(subsets):
        if subset_name == "full_12_variants":
            continue
        other = predictions[subset_name]
        other_correct = [int(r["action"] == a and r["validity"] == v) for r, a, v in zip(evaluation, other["action"], other["validity"], strict=True)]
        group_differences = [sum(full_correct[i] - other_correct[i] for i in indices_by_group[g]) / 6 for g in groups]
        observed = sum(group_differences) / len(groups)
        rng = random.Random(SEED + offset)
        samples = [sum(rng.choice(group_differences) for _ in groups) / len(groups) for _ in range(BOOTSTRAPS)]
        comparisons[subset_name] = {"full_minus_subset_joint_accuracy": observed,
                                    "cluster_bootstrap_95_ci": [percentile(samples, 0.025), percentile(samples, 0.975)]}

    prediction_path = OUTPUT / "predictions.csv"
    fields = ["diagnostic_id", "pair_id", "condition", "gold_action", "gold_validity"] + [f"{s}_{t}" for s in subsets for t in ("action", "validity")]
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for i, row in enumerate(evaluation):
            item = {"diagnostic_id": row["diagnostic_id"], "pair_id": row["pair_id"], "condition": row["condition"],
                    "gold_action": row["action"], "gold_validity": row["validity"]}
            for subset_name in subsets:
                for target in ("action", "validity"):
                    item[f"{subset_name}_{target}"] = predictions[subset_name][target][i]
            writer.writerow(item)
    report = {"scope": "character SVM training-diversity ablation", "protected_test_read": False,
              "results": results, "full_training_comparisons": comparisons}
    report_path = OUTPUT / "summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"run_plan_sha256": digest(plan_path), "predictions_sha256": digest(prediction_path),
                "summary_sha256": digest(report_path), "runner_sha256": digest(Path(__file__)),
                "model_hashes": {p.name: digest(p) for p in OUTPUT.glob("*.joblib")}}
    (OUTPUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
