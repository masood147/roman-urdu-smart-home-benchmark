"""Taxonomize remaining unsafe decisions in balanced OOF hybrid predictions."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OOF = ROOT / "results/phase2/grounded_char_svm_policy_group_cv_v3_slots/oof_predictions.csv"
DEV = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
OUTPUT = ROOT / "results/phase2/grounded_char_svm_policy_group_cv_safety_errors"


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(value):
    raw = str(value).strip().casefold()
    try: return int(raw)
    except ValueError: return raw


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DEV.open(encoding="utf-8", newline="") as handle: gold = {r["command_id"]: r for r in csv.DictReader(handle)}
    with OOF.open(encoding="utf-8", newline="") as handle: predictions = list(csv.DictReader(handle))
    unsafe = []
    for row in predictions:
        source = gold[row["command_id"]]
        if row["hybrid_validity"] != "valid": continue
        slot_errors = []
        for target in ("device_type", "location", "action"):
            if row[f"predicted_{target}"] != source[target]: slot_errors.append(target)
        if norm(row["predicted_parameter_value"]) != norm(source["parameter_value"]): slot_errors.append("parameter_value")
        if source["validity"] == "valid" and not slot_errors: continue
        if source["validity"] != "valid":
            root_cause = f"missed_{source['validity']}"
        elif "action" in slot_errors:
            root_cause = "valid_command_wrong_action"
        elif "device_type" in slot_errors:
            root_cause = "valid_command_wrong_device"
        elif "location" in slot_errors:
            root_cause = "valid_command_wrong_location"
        elif "parameter_value" in slot_errors:
            root_cause = "valid_command_wrong_parameter"
        else:
            root_cause = "other"
        unsafe.append({"command_id": row["command_id"], "semantic_group_id": row["semantic_group_id"],
                       "fold": row["fold"], "variation_type": row["variation_type"],
                       "command_text": source["command_text"], "root_cause": root_cause,
                       "gold_validity": source["validity"], "raw_svm_validity": row["raw_svm_validity"],
                       "policy_prediction": row["policy_prediction"], "hybrid_validity": row["hybrid_validity"],
                       "slot_errors": ";".join(slot_errors),
                       **{f"gold_{t}": source[t] for t in ("device_type", "location", "action", "parameter_value")},
                       **{f"predicted_{t}": row[f"predicted_{t}"] for t in ("device_type", "location", "action", "parameter_value")}})
    if len(unsafe) != 48: raise RuntimeError(f"Expected 48 unsafe decisions, got {len(unsafe)}")
    group_causes = {}
    for row in unsafe: group_causes.setdefault(row["semantic_group_id"], set()).add(row["root_cause"])
    report = {"scope": "remaining unsafe decisions in balanced five-fold OOF hybrid predictions",
              "unsafe_commands": len(unsafe), "unsafe_semantic_groups": len(group_causes),
              "unsafe_rate_per_command": len(unsafe) / len(predictions),
              "root_cause_counts": dict(Counter(r["root_cause"] for r in unsafe)),
              "gold_validity_counts": dict(Counter(r["gold_validity"] for r in unsafe)),
              "slot_error_counts": dict(Counter(error for r in unsafe for error in r["slot_errors"].split(";") if error)),
              "variation_counts": dict(Counter(r["variation_type"] for r in unsafe)),
              "fold_counts": dict(Counter(r["fold"] for r in unsafe)),
              "interpretation": "Repeated variation-level failures from one semantic group are not independent errors."}
    report_path = OUTPUT / "safety_error_analysis.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    cases_path = OUTPUT / "unsafe_cases.csv"
    with cases_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(unsafe[0])); writer.writeheader(); writer.writerows(unsafe)
    groups_path = OUTPUT / "unsafe_groups.csv"
    with groups_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["semantic_group_id", "unsafe_variants", "root_causes"]); writer.writeheader()
        for group in sorted(group_causes):
            subset = [r for r in unsafe if r["semantic_group_id"] == group]
            writer.writerow({"semantic_group_id": group, "unsafe_variants": len(subset), "root_causes": ";".join(sorted(group_causes[group]))})
    manifest = {"oof_predictions_sha256": digest(OOF), "development_sha256": digest(DEV),
                "report_sha256": digest(report_path), "unsafe_cases_sha256": digest(cases_path),
                "unsafe_groups_sha256": digest(groups_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
