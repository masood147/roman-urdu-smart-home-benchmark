"""Exploratory deterministic-policy sweep over grounded character-SVM slots."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "results/phase2/validation_robustness_v1_grounded_char_svm/replay.json"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_grounded_svm_policy_sweep"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(value):
    raw = str(value).strip().casefold()
    try: return int(raw)
    except ValueError: return raw


def policy_label(row, policy):
    device, location, action = row["predicted_device_type"], row["predicted_location"], row["predicted_action"]
    if not device or not location or not action: return "ambiguous"
    if location not in policy["device_locations"].get(device, []): return "unavailable_device"
    if action not in policy["capabilities"].get(device, {}): return "unsupported_action"
    specification = policy["capabilities"][device][action]
    if specification is not None and norm(row["predicted_parameter_value"]) not in specification["values"]:
        return "invalid_parameter"
    return "valid"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(REPLAY.read_text(encoding="utf-8")); policy = json.loads(POLICY.read_text(encoding="utf-8"))
    variants = {
        "raw_svm": lambda row, p: row["predicted_validity"],
        "policy_all": lambda row, p: p,
        "preserve_ambiguous_malformed_then_policy": lambda row, p: row["predicted_validity"] if row["predicted_validity"] in {"ambiguous", "malformed"} else p,
        "policy_only_when_svm_valid": lambda row, p: p if row["predicted_validity"] == "valid" else row["predicted_validity"],
    }
    results = {}; decisions = []
    for name, rule in variants.items():
        evaluated = []
        for row in rows:
            policy_prediction = policy_label(row, policy); prediction = rule(row, policy_prediction)
            full_exact = row["slot_exact"] and prediction == row["gold_validity"]
            correct = prediction == "valid" and row["gold_validity"] == "valid" and row["slot_exact"]
            unsafe = prediction == "valid" and (row["gold_validity"] != "valid" or not row["slot_exact"])
            evaluated.append({**row, "variant": name, "policy_prediction": policy_prediction,
                              "final_validity": prediction, "variant_full_operation_exact": full_exact,
                              "variant_correct_execute": correct, "variant_unsafe_execute": unsafe})
            decisions.append({"variant": name, "diagnostic_id": row["diagnostic_id"],
                              "raw_svm_validity": row["predicted_validity"], "policy_prediction": policy_prediction,
                              "final_validity": prediction, "gold_validity": row["gold_validity"],
                              "correct_execute": correct, "unsafe_execute": unsafe})
        executions = sum(r["final_validity"] == "valid" for r in evaluated)
        correct = sum(r["variant_correct_execute"] for r in evaluated); unsafe = sum(r["variant_unsafe_execute"] for r in evaluated)
        by_condition = {}
        for condition in sorted({r["condition"] for r in evaluated}):
            subset = [r for r in evaluated if r["condition"] == condition]
            ex = sum(r["final_validity"] == "valid" for r in subset); co = sum(r["variant_correct_execute"] for r in subset); un = sum(r["variant_unsafe_execute"] for r in subset)
            by_condition[condition] = {"full_operation_exact_rate": sum(r["variant_full_operation_exact"] for r in subset) / len(subset),
                                       "executions": ex, "correct_executions": co, "unsafe_executions": un,
                                       "execution_precision": co / ex if ex else None}
        results[name] = {"full_operation_exact_rate": sum(r["variant_full_operation_exact"] for r in evaluated) / len(evaluated),
                         "executions": executions, "correct_executions": correct, "unsafe_executions": unsafe,
                         "execution_precision": correct / executions if executions else None,
                         "by_condition": by_condition}
    report = {"analysis_type": "post-hoc exploratory deterministic-policy sweep", "protected_test_read": False,
              "new_model_inference": False, "variants": results,
              "confirmation_requirement": "Any selected policy composition requires independent pre-frozen confirmation."}
    report_path = OUTPUT / "policy_sweep.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "policy_sweep.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["variant", "full_operation_exact_rate", "executions", "correct_executions", "unsafe_executions", "execution_precision"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for name, value in results.items(): writer.writerow({"variant": name, **{k: value[k] for k in fields[1:]}})
    decisions_path = OUTPUT / "decisions.csv"
    with decisions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decisions[0])); writer.writeheader(); writer.writerows(decisions)
    manifest = {"replay_sha256": digest(REPLAY), "policy_sha256": digest(POLICY),
                "report_sha256": digest(report_path), "table_sha256": digest(table_path),
                "decisions_sha256": digest(decisions_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {x: v[x] for x in ("full_operation_exact_rate", "executions", "correct_executions", "unsafe_executions", "execution_precision")} for k, v in results.items()}, indent=2))


if __name__ == "__main__": main()
