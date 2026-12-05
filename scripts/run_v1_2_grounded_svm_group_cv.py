"""Five-fold semantic-group CV for grounded character-SVM plus deterministic policy."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/grounded_char_svm_policy_group_cv_v3_slots"
TARGETS = ("device_type", "location", "action", "parameter_value", "validity")
FOLDS = 5
SEED = 2026


def digest(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def model():
    return Pipeline([("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
                     ("classifier", LinearSVC(class_weight="balanced", random_state=SEED))])


def norm(value):
    raw = str(value).strip().casefold()
    try: return int(raw)
    except ValueError: return raw


def policy_label(prediction, policy):
    device, location, action = (prediction[k] for k in ("device_type", "location", "action"))
    if not device or not location or not action: return "ambiguous"
    if location not in policy["device_locations"].get(device, []): return "unavailable_device"
    if action not in policy["capabilities"].get(device, {}): return "unsupported_action"
    specification = policy["capabilities"][device][action]
    if specification is not None and norm(prediction["parameter_value"]) not in specification["values"]: return "invalid_parameter"
    return "valid"


def summarize(records, validity_key):
    executions = sum(r[validity_key] == "valid" for r in records)
    correct = sum(r[validity_key] == "valid" and r["gold_validity"] == "valid" and r["slot_exact"] for r in records)
    unsafe = sum(r[validity_key] == "valid" and (r["gold_validity"] != "valid" or not r["slot_exact"]) for r in records)
    return {"commands": len(records),
            "full_operation_exact_rate": sum(r["slot_exact"] and r[validity_key] == r["gold_validity"] for r in records) / len(records),
            "slot_exact_rate": sum(r["slot_exact"] for r in records) / len(records),
            "executions": executions, "correct_executions": correct, "unsafe_executions": unsafe,
            "execution_precision": correct / executions if executions else None}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DEV.open(encoding="utf-8", newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    rows = [r for r in all_rows if r["split"] == "train" and r["variation_type"] != "split_specific_colloquial_paraphrase"]
    by_group = defaultdict(list)
    for row in rows: by_group[row["semantic_group_id"]].append(row)
    strata = defaultdict(list)
    for group, values in by_group.items(): strata[(values[0]["action"], values[0]["validity"])].append(group)
    fold_groups = [set() for _ in range(FOLDS)]
    rng = random.Random(SEED)
    for groups in strata.values():
        groups = sorted(groups); rng.shuffle(groups)
        start = min(range(FOLDS), key=lambda fold: len(fold_groups[fold]))
        for index, group in enumerate(groups): fold_groups[(start + index) % FOLDS].add(group)
    if set.union(*fold_groups) != set(by_group) or sum(len(x) for x in fold_groups) != len(by_group): raise RuntimeError("Bad fold assignment")
    assignments = {group: fold for fold, groups in enumerate(fold_groups) for group in groups}
    plan = {"run_id": "grounded-char-svm-policy-5fold-group-cv-v3-slots", "status": "frozen_pre_training",
            "development_sha256": digest(DEV), "policy_sha256": digest(POLICY), "folds": FOLDS, "seed": SEED,
            "fold_group_counts": [len(x) for x in fold_groups],
            "stratification": "joint action and validity at semantic-group level; each stratum starts at the currently smallest fold",
            "targets": list(TARGETS), "training_variants": "standard 11",
            "architecture": "multi-head char 3-5 TF-IDF LinearSVC; preserve predicted ambiguous/malformed, otherwise deterministic policy",
            "protected_test_read": False, "interpretation": "internal cross-validation corroboration, not external confirmation"}
    plan_path = OUTPUT / "run_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan: raise PermissionError("Existing plan differs")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    assignment_path = OUTPUT / "fold_assignments.csv"
    with assignment_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["semantic_group_id", "fold"]); writer.writeheader()
        writer.writerows({"semantic_group_id": g, "fold": assignments[g]} for g in sorted(assignments))
    policy = json.loads(POLICY.read_text(encoding="utf-8")); out = []
    for fold in range(FOLDS):
        train = [r for r in rows if assignments[r["semantic_group_id"]] != fold]
        test = [r for r in rows if assignments[r["semantic_group_id"]] == fold]
        predicted = {}
        for target in TARGETS:
            fitted = model().fit([r["command_text"] for r in train], [r[target] for r in train])
            predicted[target] = list(fitted.predict([r["command_text"] for r in test]))
        for index, row in enumerate(test):
            slots = {target: predicted[target][index] for target in TARGETS}
            slot_exact = all(slots[k] == row[k] for k in ("device_type", "location", "action")) and norm(slots["parameter_value"]) == norm(row["parameter_value"])
            policy_prediction = policy_label(slots, policy)
            hybrid = slots["validity"] if slots["validity"] in {"ambiguous", "malformed"} else policy_prediction
            out.append({"command_id": row["command_id"], "semantic_group_id": row["semantic_group_id"], "fold": fold,
                        "variation_type": row["variation_type"], "gold_validity": row["validity"],
                        "raw_svm_validity": slots["validity"], "policy_prediction": policy_prediction,
                        "hybrid_validity": hybrid, "slot_exact": slot_exact,
                        "predicted_device_type": slots["device_type"], "predicted_location": slots["location"],
                        "predicted_action": slots["action"], "predicted_parameter_value": slots["parameter_value"]})
        print("fold", fold + 1, "of", FOLDS, "test_rows", len(test), flush=True)
    out.sort(key=lambda r: r["command_id"])
    folds = []
    for fold in range(FOLDS):
        subset = [r for r in out if r["fold"] == fold]
        folds.append({"fold": fold, "raw_svm": summarize(subset, "raw_svm_validity"),
                      "hybrid_policy": summarize(subset, "hybrid_validity")})
    report = {"scope": "five-fold semantic-group cross-validation on standard-11 training commands",
              "commands": len(out), "semantic_groups": len(by_group), "protected_test_read": False,
              "raw_svm": summarize(out, "raw_svm_validity"), "hybrid_policy": summarize(out, "hybrid_validity"),
              "folds": folds, "interpretation_guardrail": "Internal cross-validation after architecture exploration; not independent confirmation."}
    predictions_path = OUTPUT / "oof_predictions.csv"
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0])); writer.writeheader(); writer.writerows(out)
    report_path = OUTPUT / "summary.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"plan_sha256": digest(plan_path), "assignments_sha256": digest(assignment_path),
                "predictions_sha256": digest(predictions_path), "summary_sha256": digest(report_path),
                "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"raw_svm": report["raw_svm"], "hybrid_policy": report["hybrid_policy"]}, indent=2))


if __name__ == "__main__": main()
