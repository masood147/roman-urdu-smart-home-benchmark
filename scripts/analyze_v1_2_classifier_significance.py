"""Cluster-aware paired comparison of classifiers on the robustness diagnostic."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
CLASSICAL = ROOT / "results/phase2/validation_robustness_v1_frozen_classical/predictions.csv"
LLM_DIR = ROOT / "results/phase2/validation_robustness_v1_cross_model_zero_shot"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_classifier_statistics"
MODELS = ("word_tfidf_logreg", "char_tfidf_linear_svm", "qwen2.5-0.5b", "llama3.2-1b", "qwen2.5-3b", "llama3.2-3b")
SEED = 20261127
BOOTSTRAPS = 20000
PERMUTATIONS = 100000


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(probability * len(ordered)))]


def holm(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * value))
        adjusted[name] = running
    return adjusted


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    gold = {r["diagnostic_id"]: r for r in rows}
    predictions: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    with CLASSICAL.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            predictions[row["model"]][row["diagnostic_id"]] = (row["predicted_action"], row["predicted_validity"])
    for model in MODELS[2:]:
        path = LLM_DIR / model / "predictions.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            predictions[model][item["command_id"]] = (item["predicted_action"], item["predicted_validity"])
    if any(len(predictions[m]) != 450 for m in MODELS):
        raise RuntimeError("Expected 450 aligned predictions per model")

    correctness: dict[str, dict[str, int]] = {}
    group_scores: dict[str, dict[str, float]] = {}
    groups = sorted({r["pair_id"] for r in rows})
    ids_by_group = {group: [r["diagnostic_id"] for r in rows if r["pair_id"] == group] for group in groups}
    for model in MODELS:
        correctness[model] = {
            command_id: int(predictions[model][command_id] == (g["action"], g["validity"]))
            for command_id, g in gold.items()
        }
        group_scores[model] = {
            group: sum(correctness[model][i] for i in ids_by_group[group]) / len(ids_by_group[group])
            for group in groups
        }

    rng = random.Random(SEED)
    model_metrics: dict[str, object] = {}
    for model in MODELS:
        values = list(group_scores[model].values())
        samples = [sum(rng.choice(values) for _ in groups) / len(groups) for _ in range(BOOTSTRAPS)]
        condition_accuracy = {
            condition: sum(correctness[model][r["diagnostic_id"]] for r in rows if r["condition"] == condition) / 75
            for condition in sorted({r["condition"] for r in rows})
        }
        model_metrics[model] = {
            "joint_accuracy": sum(correctness[model].values()) / 450,
            "cluster_bootstrap_95_ci": [percentile(samples, 0.025), percentile(samples, 0.975)],
            "condition_accuracy": condition_accuracy,
            "condition_range": max(condition_accuracy.values()) - min(condition_accuracy.values()),
        }

    reference = "char_tfidf_linear_svm"
    comparisons: dict[str, object] = {}
    raw_p: dict[str, float] = {}
    for other in MODELS:
        if other == reference:
            continue
        differences = [group_scores[reference][g] - group_scores[other][g] for g in groups]
        observed = sum(differences) / len(differences)
        perm_rng = random.Random(SEED + MODELS.index(other))
        exceed = 0
        for _ in range(PERMUTATIONS):
            statistic = sum(d if perm_rng.random() < 0.5 else -d for d in differences) / len(differences)
            exceed += abs(statistic) >= abs(observed) - 1e-15
        p_value = (exceed + 1) / (PERMUTATIONS + 1)
        raw_p[other] = p_value
        boot_rng = random.Random(SEED + 100 + MODELS.index(other))
        bootstrap_differences = [
            sum(boot_rng.choice(differences) for _ in groups) / len(groups) for _ in range(BOOTSTRAPS)
        ]
        comparisons[other] = {
            "reference_minus_comparator_accuracy": observed,
            "cluster_bootstrap_95_ci": [percentile(bootstrap_differences, 0.025), percentile(bootstrap_differences, 0.975)],
            "paired_group_permutation_p": p_value,
        }
    adjusted = holm(raw_p)
    for other in comparisons:
        comparisons[other]["holm_adjusted_p"] = adjusted[other]

    result = {
        "scope": "cluster-aware paired action+validity classifier comparison",
        "commands": 450, "semantic_group_pairs": 75, "cluster_unit": "pair_id",
        "bootstrap_iterations": BOOTSTRAPS, "permutation_iterations": PERMUTATIONS,
        "reference_model": reference, "protected_test_read": False,
        "models": model_metrics, "paired_comparisons": comparisons,
    }
    result_path = OUTPUT / "statistics.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "model_summary.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["model", "joint_accuracy", "ci_low", "ci_high", "condition_range"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for model, metrics in model_metrics.items():
            writer.writerow({"model": model, "joint_accuracy": metrics["joint_accuracy"],
                             "ci_low": metrics["cluster_bootstrap_95_ci"][0],
                             "ci_high": metrics["cluster_bootstrap_95_ci"][1],
                             "condition_range": metrics["condition_range"]})
    manifest = {
        "diagnostic_sha256": digest(DATA), "classical_predictions_sha256": digest(CLASSICAL),
        "llm_prediction_hashes": {m: digest(LLM_DIR / m / "predictions.jsonl") for m in MODELS[2:]},
        "statistics_sha256": digest(result_path), "summary_table_sha256": digest(table_path),
        "runner_sha256": digest(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"models": model_metrics, "paired_comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
