"""Ablate inventory, capability, and parameter rules on balanced OOF slots."""

from __future__ import annotations

import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "results/phase2/grounded_char_svm_policy_group_cv_v3_slots/oof_predictions.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/grounded_char_svm_policy_component_ablation"
COMPONENTS = ("inventory", "capability", "parameter")


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(value):
    raw = str(value).strip().casefold()
    try: return int(raw)
    except ValueError: return raw


def apply_rules(row, policy, enabled):
    raw = row["raw_svm_validity"]
    if raw in {"ambiguous", "malformed"}: return raw
    device, location, action = row["predicted_device_type"], row["predicted_location"], row["predicted_action"]
    if not device or not location or not action: return "ambiguous"
    if "inventory" in enabled and location not in policy["device_locations"].get(device, []): return "unavailable_device"
    supported = action in policy["capabilities"].get(device, {})
    if "capability" in enabled and not supported: return "unsupported_action"
    if "parameter" in enabled and supported:
        specification = policy["capabilities"][device][action]
        if specification is not None and norm(row["predicted_parameter_value"]) not in specification["values"]: return "invalid_parameter"
    return "valid"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS.open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle))
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    variants = {"raw_svm": None}
    for size in range(1, len(COMPONENTS) + 1):
        for subset in combinations(COMPONENTS, size): variants["+".join(subset)] = set(subset)
    results = {}; decision_rows = []
    for name, enabled in variants.items():
        records = []
        for row in rows:
            prediction = row["raw_svm_validity"] if enabled is None else apply_rules(row, policy, enabled)
            slot_exact = row["slot_exact"] == "True"; gold = row["gold_validity"]
            exact = slot_exact and prediction == gold
            correct = prediction == "valid" and gold == "valid" and slot_exact
            unsafe = prediction == "valid" and (gold != "valid" or not slot_exact)
            records.append((gold, prediction, exact, correct, unsafe))
            decision_rows.append({"variant": name, "command_id": row["command_id"], "gold_validity": gold,
                                  "predicted_validity": prediction, "full_operation_exact": exact,
                                  "correct_execute": correct, "unsafe_execute": unsafe})
        executions = sum(p == "valid" for _, p, *_ in records); correct = sum(r[3] for r in records); unsafe = sum(r[4] for r in records)
        by_validity = {label: sum(exact for gold, _, exact, _, _ in records if gold == label) / sum(gold == label for gold, *_ in records)
                       for label in sorted({r[0] for r in records})}
        results[name] = {"components": sorted(enabled) if enabled is not None else [],
                         "full_operation_exact_rate": sum(r[2] for r in records) / len(records),
                         "executions": executions, "correct_executions": correct, "unsafe_executions": unsafe,
                         "execution_precision": correct / executions if executions else None,
                         "full_operation_accuracy_by_gold_validity": by_validity}
    report = {"scope": "policy-component ablation on balanced five-fold OOF grounded slots",
              "commands": len(rows), "semantic_groups": len({r["semantic_group_id"] for r in rows}),
              "analysis_type": "post-hoc internal cross-validation replay", "protected_test_read": False,
              "rule_order": ["preserve SVM ambiguous/malformed", "inventory", "capability", "parameter"],
              "variants": results}
    report_path = OUTPUT / "component_ablation.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "component_ablation.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["variant", "full_operation_exact_rate", "executions", "correct_executions", "unsafe_executions", "execution_precision"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for name, value in results.items(): writer.writerow({"variant": name, **{k: value[k] for k in fields[1:]}})
    decisions_path = OUTPUT / "decisions.csv"
    with decisions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decision_rows[0])); writer.writeheader(); writer.writerows(decision_rows)
    manifest = {"oof_predictions_sha256": digest(PREDICTIONS), "policy_sha256": digest(POLICY),
                "report_sha256": digest(report_path), "table_sha256": digest(table_path),
                "decisions_sha256": digest(decisions_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {x: v[x] for x in ("full_operation_exact_rate", "correct_executions", "unsafe_executions", "execution_precision")} for k, v in results.items()}, indent=2))


if __name__ == "__main__": main()
