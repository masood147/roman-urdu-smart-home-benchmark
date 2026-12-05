"""Variation-family robustness analysis for balanced OOF grounded predictions."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "results/phase2/grounded_char_svm_policy_group_cv_v3_slots/oof_predictions.csv"
OUTPUT = ROOT / "results/phase2/grounded_char_svm_policy_group_cv_variation_robustness"
SEED = 20261127


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def percentile(values, p):
    values = sorted(values); return values[min(len(values) - 1, int(p * len(values)))]
def exact_mcnemar(a, b):
    n = a + b
    if not n: return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / (2 ** n))
def holm(pvalues):
    ordered = sorted(pvalues.items(), key=lambda x: x[1]); out = {}; running = 0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p)); out[name] = running
    return out


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS.open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle))
    for row in rows:
        slot = row["slot_exact"] == "True"; gold = row["gold_validity"]
        row["raw_exact"] = slot and row["raw_svm_validity"] == gold
        row["hybrid_exact"] = slot and row["hybrid_validity"] == gold
        row["hybrid_correct_exec"] = slot and gold == "valid" and row["hybrid_validity"] == "valid"
        row["hybrid_unsafe"] = row["hybrid_validity"] == "valid" and (gold != "valid" or not slot)
    variations = sorted({r["variation_type"] for r in rows}); results = {}
    for offset, variation in enumerate(variations):
        subset = [r for r in rows if r["variation_type"] == variation]
        rng = random.Random(SEED + offset); values = [int(r["hybrid_exact"]) for r in subset]
        samples = [sum(rng.choice(values) for _ in values) / len(values) for _ in range(10000)]
        executions = sum(r["hybrid_validity"] == "valid" for r in subset)
        correct = sum(r["hybrid_correct_exec"] for r in subset); unsafe = sum(r["hybrid_unsafe"] for r in subset)
        results[variation] = {"commands": len(subset),
                              "raw_svm_full_operation_accuracy": sum(r["raw_exact"] for r in subset) / len(subset),
                              "hybrid_full_operation_accuracy": sum(r["hybrid_exact"] for r in subset) / len(subset),
                              "hybrid_bootstrap_95_ci": [percentile(samples, 0.025), percentile(samples, 0.975)],
                              "hybrid_executions": executions, "hybrid_correct_executions": correct,
                              "hybrid_unsafe_executions": unsafe, "hybrid_execution_precision": correct / executions if executions else None}
    canonical = {r["semantic_group_id"]: bool(r["hybrid_exact"]) for r in rows if r["variation_type"] == "canonical"}
    comparisons = {}; raw_p = {}
    for variation in variations:
        if variation == "canonical": continue
        other = {r["semantic_group_id"]: bool(r["hybrid_exact"]) for r in rows if r["variation_type"] == variation}
        canonical_only = sum(canonical[g] and not other[g] for g in canonical)
        other_only = sum(not canonical[g] and other[g] for g in canonical)
        p = exact_mcnemar(canonical_only, other_only); raw_p[variation] = p
        comparisons[variation] = {"accuracy_delta_from_canonical": results[variation]["hybrid_full_operation_accuracy"] - results["canonical"]["hybrid_full_operation_accuracy"],
                                  "canonical_correct_variant_wrong": canonical_only,
                                  "canonical_wrong_variant_correct": other_only, "mcnemar_exact_p": p}
    adjusted = holm(raw_p)
    for variation in comparisons: comparisons[variation]["holm_adjusted_p"] = adjusted[variation]
    report = {"scope": "linguistic-variation robustness in balanced five-fold semantic-group CV",
              "commands": len(rows), "semantic_groups": 350, "commands_per_variation": 350,
              "protected_test_read": False, "variations": results,
              "paired_comparisons_vs_canonical": comparisons,
              "hybrid_accuracy_range": max(v["hybrid_full_operation_accuracy"] for v in results.values()) - min(v["hybrid_full_operation_accuracy"] for v in results.values())}
    report_path = OUTPUT / "variation_robustness.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "variation_robustness.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["variation", "raw_svm_full_operation_accuracy", "hybrid_full_operation_accuracy", "ci_low", "ci_high", "hybrid_unsafe_executions", "hybrid_execution_precision"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for name, value in results.items(): writer.writerow({"variation": name,
            "raw_svm_full_operation_accuracy": value["raw_svm_full_operation_accuracy"],
            "hybrid_full_operation_accuracy": value["hybrid_full_operation_accuracy"],
            "ci_low": value["hybrid_bootstrap_95_ci"][0], "ci_high": value["hybrid_bootstrap_95_ci"][1],
            "hybrid_unsafe_executions": value["hybrid_unsafe_executions"],
            "hybrid_execution_precision": value["hybrid_execution_precision"]})
    manifest = {"oof_predictions_sha256": digest(PREDICTIONS), "report_sha256": digest(report_path),
                "table_sha256": digest(table_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"variation_metrics": results, "accuracy_range": report["hybrid_accuracy_range"]}, indent=2))


if __name__ == "__main__": main()
