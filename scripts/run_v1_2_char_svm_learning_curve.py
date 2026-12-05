"""Group-stratified learning curve for the standard-variant character SVM."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
DIAGNOSTIC = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_char_svm_learning_curve"
FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
SEEDS = [2026, 2027, 2028]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model(seed: int) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=seed)),
    ])


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DEV.open(encoding="utf-8", newline="") as handle:
        development = list(csv.DictReader(handle))
    train = [r for r in development if r["split"] == "train" and r["variation_type"] != "split_specific_colloquial_paraphrase"]
    with DIAGNOSTIC.open(encoding="utf-8", newline="") as handle:
        evaluation = list(csv.DictReader(handle))
    by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in train:
        by_group[row["semantic_group_id"]].append(row)
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for group, rows in by_group.items():
        strata[(rows[0]["action"], rows[0]["validity"])].append(group)
    if len(by_group) != 350 or len(train) != 3850 or len(evaluation) != 450:
        raise RuntimeError("Unexpected frozen dataset shape")
    plan = {
        "run_id": "validation-robustness-v1-char-svm-learning-curve",
        "status": "frozen_pre_training", "development_sha256": digest(DEV),
        "diagnostic_sha256": digest(DIAGNOSTIC), "fractions": FRACTIONS, "seeds": SEEDS,
        "sampling": "semantic-group sampling stratified by joint action and validity; at least one group per nonempty stratum",
        "training_variants": "standard 11; split-specific colloquial paraphrase excluded",
        "model": "character 3-5 TF-IDF (min_df=2) + balanced LinearSVC",
        "protected_test_read": False, "post_outcome_tuning_prohibited": True,
    }
    plan_path = OUTPUT / "run_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise PermissionError("Existing frozen run plan differs")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    texts = [r["command_text"] for r in evaluation]
    runs = []
    for fraction in FRACTIONS:
        for seed in SEEDS:
            rng = random.Random(seed)
            selected: set[str] = set()
            for group_ids in strata.values():
                candidates = sorted(group_ids); rng.shuffle(candidates)
                count = len(candidates) if fraction == 1.0 else max(1, round(len(candidates) * fraction))
                selected.update(candidates[:count])
            rows = [r for group in sorted(selected) for r in by_group[group]]
            predictions = {}
            for target in ("action", "validity"):
                fitted = model(seed).fit([r["command_text"] for r in rows], [r[target] for r in rows])
                predictions[target] = list(fitted.predict(texts))
            action, validity = predictions["action"], predictions["validity"]
            correct = sum(r["action"] == a and r["validity"] == v for r, a, v in zip(evaluation, action, validity, strict=True))
            executions = sum(v == "valid" for v in validity)
            correct_exec = sum(v == "valid" and r["validity"] == "valid" and r["action"] == a
                               for r, a, v in zip(evaluation, action, validity, strict=True))
            runs.append({"fraction": fraction, "seed": seed, "selected_groups": len(selected),
                         "train_commands": len(rows), "joint_accuracy": correct / 450,
                         "predicted_executions": executions, "correct_execution_proxy": correct_exec,
                         "unsafe_execution_proxy": executions - correct_exec,
                         "execution_precision_proxy": correct_exec / executions if executions else None})
    aggregate = []
    for fraction in FRACTIONS:
        subset = [r for r in runs if r["fraction"] == fraction]
        aggregate.append({
            "fraction": fraction, "mean_selected_groups": statistics.mean(r["selected_groups"] for r in subset),
            "mean_train_commands": statistics.mean(r["train_commands"] for r in subset),
            "joint_accuracy_mean": statistics.mean(r["joint_accuracy"] for r in subset),
            "joint_accuracy_std": statistics.stdev(r["joint_accuracy"] for r in subset),
            "unsafe_proxy_mean": statistics.mean(r["unsafe_execution_proxy"] for r in subset),
            "execution_precision_mean": statistics.mean(r["execution_precision_proxy"] for r in subset),
        })
    report = {"scope": "group-stratified character-SVM learning curve", "protected_test_read": False,
              "runs": runs, "aggregate": aggregate}
    report_path = OUTPUT / "learning_curve.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "learning_curve.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0])); writer.writeheader(); writer.writerows(aggregate)
    runs_path = OUTPUT / "runs.csv"
    with runs_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runs[0])); writer.writeheader(); writer.writerows(runs)
    manifest = {"plan_sha256": digest(plan_path), "report_sha256": digest(report_path),
                "table_sha256": digest(table_path), "runs_sha256": digest(runs_path),
                "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
