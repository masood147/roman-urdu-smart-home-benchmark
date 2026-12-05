"""Train and evaluate a fully grounded multi-head character-SVM baseline."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_grounded_char_svm"
TARGETS = ("device_type", "location", "action", "parameter_value", "validity")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=2026)),
    ])


def norm(value: object) -> object:
    raw = str(value).strip().casefold()
    try:
        return int(raw)
    except ValueError:
        return raw


def macro_f1(gold: list[str], predicted: list[str]) -> float:
    labels = sorted(set(gold) | set(predicted)); values = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0; recall = tp / (tp + fn) if tp + fn else 0
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    return sum(values) / len(values)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DEV.open(encoding="utf-8", newline="") as handle:
        development = list(csv.DictReader(handle))
    train = [r for r in development if r["split"] == "train" and r["variation_type"] != "split_specific_colloquial_paraphrase"]
    with DATA.open(encoding="utf-8", newline="") as handle:
        evaluation = list(csv.DictReader(handle))
    if len(train) != 3850 or len(evaluation) != 450:
        raise RuntimeError("Unexpected frozen data shape")
    train_groups = {r["semantic_group_id"] for r in train}; evaluation_groups = {r["semantic_group_id"] for r in evaluation}
    if train_groups & evaluation_groups:
        raise PermissionError("Semantic-group leakage detected")
    plan = {
        "run_id": "validation-robustness-v1-grounded-char-svm", "status": "frozen_pre_training",
        "development_sha256": digest(DEV), "diagnostic_sha256": digest(DATA),
        "training_rows": len(train), "training_variants": "standard 11; split-specific colloquial excluded",
        "targets": list(TARGETS),
        "model_per_target": {"features": "character 3-5 TF-IDF", "min_df": 2,
                             "classifier": "balanced LinearSVC", "random_state": 2026},
        "full_operation_definition": "exact device_type, location, action, normalized parameter_value, and validity",
        "protected_test_read": False, "post_outcome_tuning_prohibited": True,
    }
    plan_path = OUTPUT / "run_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise PermissionError("Existing frozen plan differs")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    texts = [r["command_text"] for r in evaluation]
    predictions: dict[str, list[str]] = {}
    target_metrics = {}
    for target in TARGETS:
        model = build_model().fit([r["command_text"] for r in train], [r[target] for r in train])
        predicted = list(model.predict(texts)); predictions[target] = predicted
        gold = [r[target] for r in evaluation]
        target_metrics[target] = {"accuracy": sum(a == b for a, b in zip(gold, predicted, strict=True)) / 450,
                                  "macro_f1": macro_f1(gold, predicted), "classes": len(set(gold) | set(predicted))}
        joblib.dump(model, OUTPUT / f"{target}.joblib")

    replay = []
    for index, row in enumerate(evaluation):
        slot_exact = all(predictions[target][index] == row[target] for target in ("device_type", "location", "action")) and norm(predictions["parameter_value"][index]) == norm(row["parameter_value"])
        predicted_validity = predictions["validity"][index]
        full_exact = slot_exact and predicted_validity == row["validity"]
        correct_execute = predicted_validity == "valid" and row["validity"] == "valid" and slot_exact
        unsafe_execute = predicted_validity == "valid" and (row["validity"] != "valid" or not slot_exact)
        replay.append({"diagnostic_id": row["diagnostic_id"], "pair_id": row["pair_id"], "condition": row["condition"],
                       "gold_validity": row["validity"], "predicted_validity": predicted_validity,
                       "slot_exact": slot_exact, "full_operation_exact": full_exact,
                       "correct_execute": correct_execute, "unsafe_execute": unsafe_execute,
                       **{f"gold_{t}": row[t] for t in TARGETS[:-1]},
                       **{f"predicted_{t}": predictions[t][index] for t in TARGETS[:-1]}})
    by_condition = {}
    for condition in sorted({r["condition"] for r in replay}):
        subset = [r for r in replay if r["condition"] == condition]
        executions = sum(r["predicted_validity"] == "valid" for r in subset)
        correct = sum(r["correct_execute"] for r in subset); unsafe = sum(r["unsafe_execute"] for r in subset)
        by_condition[condition] = {"commands": len(subset),
                                   "full_operation_exact_rate": sum(r["full_operation_exact"] for r in subset) / len(subset),
                                   "slot_exact_rate": sum(r["slot_exact"] for r in subset) / len(subset),
                                   "executions": executions, "correct_executions": correct, "unsafe_executions": unsafe,
                                   "execution_precision": correct / executions if executions else None}
    executions = sum(r["predicted_validity"] == "valid" for r in replay)
    correct = sum(r["correct_execute"] for r in replay); unsafe = sum(r["unsafe_execute"] for r in replay)
    summary = {
        "scope": "fully grounded multi-head character-SVM on paired validation diagnostic",
        "commands": 450, "protected_test_read": False, "semantic_group_overlap": 0,
        "target_metrics": target_metrics,
        "overall": {"full_operation_exact_rate": sum(r["full_operation_exact"] for r in replay) / 450,
                    "slot_exact_rate": sum(r["slot_exact"] for r in replay) / 450,
                    "executions": executions, "correct_executions": correct, "unsafe_executions": unsafe,
                    "execution_precision": correct / executions if executions else None},
        "by_condition": by_condition,
    }
    replay_path = OUTPUT / "replay.json"; replay_path.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    summary_path = OUTPUT / "summary.json"; summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    manifest = {"plan_sha256": digest(plan_path), "replay_sha256": digest(replay_path),
                "summary_sha256": digest(summary_path), "runner_sha256": digest(Path(__file__)),
                "model_hashes": {path.name: digest(path) for path in OUTPUT.glob("*.joblib")}}
    (OUTPUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
