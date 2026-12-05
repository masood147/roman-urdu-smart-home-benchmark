"""Cluster-aware statistics for the balanced grounded SVM-policy group CV."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "results/phase2/grounded_char_svm_policy_group_cv_v2_balanced/oof_predictions.csv"
OUTPUT = ROOT / "results/phase2/grounded_char_svm_policy_group_cv_v2_statistics"
SEED = 20261127


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def percentile(values, p):
    values = sorted(values); return values[min(len(values) - 1, int(p * len(values)))]
def exact_mcnemar(a, b):
    n = a + b
    if not n: return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / (2 ** n))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS.open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle))
    for row in rows:
        slot = row["slot_exact"] == "True"; gold = row["gold_validity"]
        row["raw_exact"] = slot and row["raw_svm_validity"] == gold
        row["hybrid_exact"] = slot and row["hybrid_validity"] == gold
        row["raw_correct_exec"] = slot and gold == "valid" and row["raw_svm_validity"] == "valid"
        row["hybrid_correct_exec"] = slot and gold == "valid" and row["hybrid_validity"] == "valid"
        row["raw_unsafe"] = row["raw_svm_validity"] == "valid" and (gold != "valid" or not slot)
        row["hybrid_unsafe"] = row["hybrid_validity"] == "valid" and (gold != "valid" or not slot)
    groups = defaultdict(list)
    for row in rows: groups[row["semantic_group_id"]].append(row)
    differences = [sum(int(r["hybrid_exact"]) - int(r["raw_exact"]) for r in values) / len(values) for values in groups.values()]
    observed = sum(differences) / len(differences); rng = random.Random(SEED)
    boot = [sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(20000)]
    perm_rng = random.Random(SEED + 1); exceed = 0
    for _ in range(100000):
        statistic = sum(d if perm_rng.random() < 0.5 else -d for d in differences) / len(differences)
        exceed += abs(statistic) >= abs(observed) - 1e-15
    unsafe_removed = sum(r["raw_unsafe"] and not r["hybrid_unsafe"] for r in rows)
    unsafe_introduced = sum(not r["raw_unsafe"] and r["hybrid_unsafe"] for r in rows)
    correct_gained = sum(not r["raw_correct_exec"] and r["hybrid_correct_exec"] for r in rows)
    correct_lost = sum(r["raw_correct_exec"] and not r["hybrid_correct_exec"] for r in rows)
    by_validity = {}
    for label in sorted({r["gold_validity"] for r in rows}):
        subset = [r for r in rows if r["gold_validity"] == label]
        by_validity[label] = {"commands": len(subset),
                              "raw_full_operation_accuracy": sum(r["raw_exact"] for r in subset) / len(subset),
                              "hybrid_full_operation_accuracy": sum(r["hybrid_exact"] for r in subset) / len(subset)}
    report = {
        "scope": "cluster-aware paired statistics for balanced five-fold group CV",
        "semantic_groups": len(groups), "commands": len(rows), "protected_test_read": False,
        "hybrid_minus_raw_accuracy": observed,
        "cluster_bootstrap_95_ci": [percentile(boot, 0.025), percentile(boot, 0.975)],
        "paired_group_permutation_p": (exceed + 1) / 100001,
        "unsafe_transitions": {"raw_unsafe_removed_by_hybrid": unsafe_removed,
                               "unsafe_introduced_by_hybrid": unsafe_introduced,
                               "exact_mcnemar_p": exact_mcnemar(unsafe_removed, unsafe_introduced)},
        "correct_execution_transitions": {"correct_gained": correct_gained, "correct_lost": correct_lost,
                                          "exact_mcnemar_p": exact_mcnemar(correct_gained, correct_lost)},
        "by_gold_validity": by_validity,
        "interpretation_guardrail": "Internal cross-validation after architecture exploration; p-values do not make it external confirmation."
    }
    report_path = OUTPUT / "statistics.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"oof_predictions_sha256": digest(PREDICTIONS), "statistics_sha256": digest(report_path),
                "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
