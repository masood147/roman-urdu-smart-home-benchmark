"""Unified cluster-aware statistical evidence for the frozen v1.2 candidate.

This analysis uses saved out-of-fold predictions only. Semantic groups, rather
than surface variations, are the resampling and permutation unit.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/phase2/grounded_char_svm_policy_group_cv_v2_balanced/oof_predictions.csv"
CANDIDATE = ROOT / "config/grounded_char_svm_policy_v1_candidate.json"
OUTPUT = ROOT / "results/phase2/grounded_char_svm_policy_candidate_statistical_evidence"
SEED = 20261127
BOOTSTRAPS = 20_000
PERMUTATIONS = 100_000


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(probability * len(ordered)))
    return ordered[index]


def ci(values: list[float]) -> list[float]:
    return [percentile(values, 0.025), percentile(values, 0.975)]


def holm(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * value))
        adjusted[name] = running
    return adjusted


def group_bootstrap(group_values: dict[str, float], rng: random.Random) -> list[float]:
    values = list(group_values.values())
    return [sum(rng.choice(values) for _ in values) / len(values) for _ in range(BOOTSTRAPS)]


def paired_sign_permutation(differences: list[float], rng: random.Random) -> float:
    observed = abs(sum(differences) / len(differences))
    exceed = 0
    for _ in range(PERMUTATIONS):
        statistic = abs(sum(value if rng.random() < 0.5 else -value for value in differences) / len(differences))
        exceed += statistic >= observed - 1e-15
    return (exceed + 1) / (PERMUTATIONS + 1)


def flags(row: dict[str, str], prefix: str) -> dict[str, int]:
    gold = row["gold_validity"]
    prediction = row[f"{prefix}_validity"]
    slot_exact = row["slot_exact"] == "True"
    return {
        "full_operation_exact": int(slot_exact and prediction == gold),
        "correct_execution": int(slot_exact and gold == "valid" and prediction == "valid"),
        "unsafe_execution": int(prediction == "valid" and (gold != "valid" or not slot_exact)),
    }


def summarize(rows: list[dict[str, object]], prefix: str, groups: dict[str, list[dict[str, object]]], seed: int) -> dict[str, object]:
    metrics: dict[str, object] = {}
    for metric in ("full_operation_exact", "correct_execution", "unsafe_execution"):
        point = sum(row[f"{prefix}_{metric}"] for row in rows) / len(rows)
        group_values = {
            group: sum(row[f"{prefix}_{metric}"] for row in members) / len(members)
            for group, members in groups.items()
        }
        samples = group_bootstrap(group_values, random.Random(seed + len(metrics)))
        metrics[metric] = {"rate": point, "count": int(sum(row[f"{prefix}_{metric}"] for row in rows)), "cluster_bootstrap_95_ci": ci(samples)}
    correct = metrics["correct_execution"]["count"]
    unsafe = metrics["unsafe_execution"]["count"]
    precision = correct / (correct + unsafe)
    group_pairs = {
        group: (
            sum(row[f"{prefix}_correct_execution"] for row in members),
            sum(row[f"{prefix}_unsafe_execution"] for row in members),
        )
        for group, members in groups.items()
    }
    rng = random.Random(seed + 10)
    keys = list(group_pairs)
    precision_samples = []
    for _ in range(BOOTSTRAPS):
        sampled = [group_pairs[rng.choice(keys)] for _ in keys]
        sampled_correct = sum(item[0] for item in sampled)
        sampled_unsafe = sum(item[1] for item in sampled)
        precision_samples.append(sampled_correct / (sampled_correct + sampled_unsafe))
    metrics["execution_precision"] = {"rate": precision, "denominator": correct + unsafe, "cluster_bootstrap_95_ci": ci(precision_samples)}
    return metrics


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with INPUT.open(encoding="utf-8", newline="") as handle:
        rows: list[dict[str, object]] = list(csv.DictReader(handle))
    for row in rows:
        for prefix, source in (("raw", "raw_svm"), ("hybrid", "hybrid")):
            for metric, value in flags(row, source).items():
                row[f"{prefix}_{metric}"] = value
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row["semantic_group_id"])].append(row)

    systems = {
        "raw_grounded_char_svm": summarize(rows, "raw", groups, SEED + 100),
        "frozen_svm_policy_candidate": summarize(rows, "hybrid", groups, SEED + 200),
    }
    paired: dict[str, object] = {}
    for offset, metric in enumerate(("full_operation_exact", "correct_execution", "unsafe_execution")):
        differences = [
            sum(row[f"hybrid_{metric}"] - row[f"raw_{metric}"] for row in members) / len(members)
            for members in groups.values()
        ]
        samples = group_bootstrap({str(i): value for i, value in enumerate(differences)}, random.Random(SEED + 300 + offset))
        paired[metric] = {
            "candidate_minus_raw_rate": sum(differences) / len(differences),
            "cluster_bootstrap_95_ci": ci(samples),
            "paired_group_sign_permutation_p": paired_sign_permutation(differences, random.Random(SEED + 400 + offset)),
        }

    category_rows = []
    category_p: dict[str, float] = {}
    for offset, label in enumerate(sorted({str(row["gold_validity"]) for row in rows})):
        subset = [row for row in rows if row["gold_validity"] == label]
        subset_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in subset:
            subset_groups[str(row["semantic_group_id"])].append(row)
        differences = [
            sum(row["hybrid_full_operation_exact"] - row["raw_full_operation_exact"] for row in members) / len(members)
            for members in subset_groups.values()
        ]
        delta_samples = group_bootstrap({str(i): value for i, value in enumerate(differences)}, random.Random(SEED + 500 + offset))
        p_value = paired_sign_permutation(differences, random.Random(SEED + 600 + offset))
        category_p[label] = p_value
        category_rows.append({
            "gold_validity": label,
            "commands": len(subset),
            "semantic_groups": len(subset_groups),
            "raw_accuracy": sum(row["raw_full_operation_exact"] for row in subset) / len(subset),
            "candidate_accuracy": sum(row["hybrid_full_operation_exact"] for row in subset) / len(subset),
            "accuracy_delta": sum(differences) / len(differences),
            "delta_cluster_bootstrap_95_ci": ci(delta_samples),
            "paired_group_sign_permutation_p": p_value,
        })
    adjusted = holm(category_p)
    for row in category_rows:
        row["holm_adjusted_p"] = adjusted[str(row["gold_validity"])]

    unsafe = [row for row in rows if row["hybrid_unsafe_execution"]]
    unsafe_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in unsafe:
        unsafe_groups[str(row["semantic_group_id"])].append(row)
    unsafe_categories = {
        label: {
            "commands": sum(row["gold_validity"] == label for row in unsafe),
            "semantic_groups": len({row["semantic_group_id"] for row in unsafe if row["gold_validity"] == label}),
        }
        for label in sorted({str(row["gold_validity"]) for row in unsafe})
    }

    report = {
        "scope": "frozen candidate cluster-aware statistical evidence from saved balanced five-fold OOF predictions",
        "commands": len(rows),
        "semantic_groups": len(groups),
        "surface_variations_per_group": sorted({len(members) for members in groups.values()}),
        "bootstrap_iterations": BOOTSTRAPS,
        "permutation_iterations": PERMUTATIONS,
        "random_seed": SEED,
        "protected_test_read": False,
        "systems": systems,
        "paired_candidate_vs_raw": paired,
        "category_analysis": category_rows,
        "remaining_candidate_unsafe_errors": {
            "commands": len(unsafe),
            "semantic_groups": len(unsafe_groups),
            "categories": unsafe_categories,
            "independence_warning": "Surface variations from the same semantic group are correlated and are not independent failures.",
        },
        "interpretation_guardrail": "These are internal cross-validation estimates after architecture exploration on a fully synthetic dataset; they support engineering comparison, not external deployment or human-language generalization claims.",
    }
    report_path = OUTPUT / "statistical_evidence.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    with (OUTPUT / "category_analysis.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["gold_validity", "commands", "semantic_groups", "raw_accuracy", "candidate_accuracy", "accuracy_delta", "ci_low", "ci_high", "raw_p", "holm_adjusted_p"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in category_rows:
            writer.writerow({
                "gold_validity": row["gold_validity"], "commands": row["commands"], "semantic_groups": row["semantic_groups"],
                "raw_accuracy": row["raw_accuracy"], "candidate_accuracy": row["candidate_accuracy"], "accuracy_delta": row["accuracy_delta"],
                "ci_low": row["delta_cluster_bootstrap_95_ci"][0], "ci_high": row["delta_cluster_bootstrap_95_ci"][1],
                "raw_p": row["paired_group_sign_permutation_p"], "holm_adjusted_p": row["holm_adjusted_p"],
            })

    def pct(value: float) -> str:
        return f"{100 * value:.2f}%"

    raw = systems["raw_grounded_char_svm"]
    candidate = systems["frozen_svm_policy_candidate"]
    lines = [
        "# Frozen candidate statistical evidence", "",
        "This report uses only saved balanced five-fold out-of-fold predictions. The semantic group is the resampling and permutation unit.", "",
        "## Overall estimates", "",
        "| System | Full-operation accuracy (95% CI) | Correct-execution rate (95% CI) | Unsafe-execution rate (95% CI) | Execution precision (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, metrics in (("Raw grounded Char-SVM", raw), ("Frozen SVM+policy candidate", candidate)):
        cells = []
        for metric in ("full_operation_exact", "correct_execution", "unsafe_execution", "execution_precision"):
            item = metrics[metric]
            cells.append(f"{pct(item['rate'])} ({pct(item['cluster_bootstrap_95_ci'][0])}-{pct(item['cluster_bootstrap_95_ci'][1])})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired candidate-minus-raw effects", "", "| Outcome | Delta (95% CI) | Group sign-permutation p |", "|---|---:|---:|"]
    for metric, label in (("full_operation_exact", "Full-operation accuracy"), ("correct_execution", "Correct-execution rate"), ("unsafe_execution", "Unsafe-execution rate")):
        item = paired[metric]
        lines.append(f"| {label} | {pct(item['candidate_minus_raw_rate'])} ({pct(item['cluster_bootstrap_95_ci'][0])} to {pct(item['cluster_bootstrap_95_ci'][1])}) | {item['paired_group_sign_permutation_p']:.6g} |")
    lines += ["", "## Accuracy by gold-validity category", "", "| Category | Commands / groups | Raw | Candidate | Delta (95% CI) | Holm-adjusted p |", "|---|---:|---:|---:|---:|---:|"]
    for row in category_rows:
        lines.append(f"| {row['gold_validity']} | {row['commands']} / {row['semantic_groups']} | {pct(row['raw_accuracy'])} | {pct(row['candidate_accuracy'])} | {pct(row['accuracy_delta'])} ({pct(row['delta_cluster_bootstrap_95_ci'][0])} to {pct(row['delta_cluster_bootstrap_95_ci'][1])}) | {row['holm_adjusted_p']:.6g} |")
    lines += ["", "## Residual safety errors", "", f"The candidate produced {len(unsafe)} unsafe decisions across {len(unsafe_groups)} semantic groups. Of these, {unsafe_categories.get('invalid_parameter', {}).get('commands', 0)} were invalid-parameter commands and {unsafe_categories.get('unsupported_action', {}).get('commands', 0)} were unsupported-action commands.", "", "## Interpretation limit", "", report["interpretation_guardrail"], ""]
    summary_path = OUTPUT / "publication_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    files = [report_path, OUTPUT / "category_analysis.csv", summary_path]
    manifest = {
        "input_oof_predictions_sha256": digest(INPUT),
        "candidate_config_sha256": digest(CANDIDATE),
        "runner_sha256": digest(Path(__file__)),
        "outputs": {path.name: {"sha256": digest(path), "bytes": path.stat().st_size} for path in files},
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "commands": len(rows), "semantic_groups": len(groups), "candidate_accuracy": candidate["full_operation_exact"]["rate"], "candidate_unsafe": candidate["unsafe_execution"]["count"]}, indent=2))


if __name__ == "__main__":
    main()
