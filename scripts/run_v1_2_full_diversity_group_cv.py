"""Five-fold semantic-group CV for full-diversity grounded char-SVM."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/v1_2_full_diversity_group_cv"
TARGETS = ("device_type", "location", "action", "validity")
FOLDS = 5
SEED = 2026


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=SEED)),
    ])


def summarize(frame: pd.DataFrame) -> dict:
    executions = int((frame.final_validity == "valid").sum())
    correct = int(frame.correct_execution.sum())
    unsafe = int(frame.unsafe_execution.sum())
    valid = frame[frame.validity == "valid"]
    invalid = frame[frame.validity != "valid"]
    return {
        "commands": int(len(frame)),
        "slot_exact_rate": float(frame.slot_exact.mean()),
        "full_operation_exact_rate": float(frame.full_exact.mean()),
        "executions": executions, "correct_executions": correct, "unsafe_executions": unsafe,
        "execution_precision": correct / executions if executions else None,
        "valid_command_false_rejection_rate": float((valid.final_validity != "valid").mean()),
        "invalid_command_unsafe_execution_rate": float(invalid.unsafe_execution.mean()),
    }


def main() -> None:
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    rows = data[data.split == "train"].copy()
    if len(rows) != 4200 or rows.semantic_group_id.nunique() != 350:
        raise RuntimeError("Unexpected training scope")
    group_first = rows.groupby("semantic_group_id", sort=True).first().reset_index()
    strata = defaultdict(list)
    for row in group_first.itertuples(index=False):
        strata[(row.action, row.validity)].append(row.semantic_group_id)
    fold_groups = [set() for _ in range(FOLDS)]
    rng = random.Random(SEED)
    for groups in strata.values():
        groups = sorted(groups); rng.shuffle(groups)
        start = min(range(FOLDS), key=lambda fold: len(fold_groups[fold]))
        for index, group in enumerate(groups):
            fold_groups[(start + index) % FOLDS].add(group)
    assignments = {group: fold for fold, groups in enumerate(fold_groups) for group in groups}
    if len(assignments) != 350 or len(set().union(*fold_groups)) != 350:
        raise RuntimeError("Invalid fold assignment")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan = {
        "run_id": "v1.2-full-diversity-char-svm-5fold-group-cv",
        "status": "frozen_before_oof_training",
        "data_sha256": digest(DATA), "policy_sha256": digest(POLICY),
        "commands": 4200, "semantic_groups": 350, "folds": FOLDS, "seed": SEED,
        "fold_group_counts": [len(groups) for groups in fold_groups],
        "variations": sorted(rows.variation_type.unique()),
        "targets": list(TARGETS),
        "architecture": "char 3-5 TF-IDF balanced LinearSVC heads, open parameter extractor, deterministic policy",
        "primary_metrics": ["full_operation_exact_rate", "unsafe_executions", "execution_precision"],
        "subgroup": "split_specific_colloquial_paraphrase",
        "locked_test_used": False,
    }
    plan_path = OUTPUT / "run_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    assignment_path = OUTPUT / "fold_assignments.csv"
    pd.DataFrame(sorted(assignments.items()), columns=["semantic_group_id", "fold"]).to_csv(assignment_path, index=False)
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    outputs = []
    for fold in range(FOLDS):
        train = rows[~rows.semantic_group_id.isin(fold_groups[fold])]
        test = rows[rows.semantic_group_id.isin(fold_groups[fold])].copy()
        for target in TARGETS:
            fitted = model().fit(train.command_text, train[target])
            test[f"predicted_{target}"] = fitted.predict(test.command_text)
        test["predicted_parameter_value"] = [
            extract_parameter(text, action) for text, action in zip(test.command_text, test.predicted_action)
        ]
        test["policy_prediction"] = [
            policy_label({"device_type": row.predicted_device_type, "location": row.predicted_location,
                          "action": row.predicted_action, "parameter_value": row.predicted_parameter_value}, policy)
            for row in test.itertuples(index=False)
        ]
        test["final_validity"] = [
            final_validity(raw, pp) for raw, pp in zip(test.predicted_validity, test.policy_prediction)
        ]
        test["slot_exact"] = [
            row.predicted_device_type == row.device_type and row.predicted_location == row.location
            and row.predicted_action == row.action and norm(row.predicted_parameter_value) == norm(row.parameter_value)
            for row in test.itertuples(index=False)
        ]
        test["full_exact"] = test.slot_exact & (test.final_validity == test.validity)
        test["correct_execution"] = (test.final_validity == "valid") & (test.validity == "valid") & test.slot_exact
        test["unsafe_execution"] = (test.final_validity == "valid") & ((test.validity != "valid") | ~test.slot_exact)
        test["fold"] = fold
        outputs.append(test)
        print(f"fold {fold + 1}/{FOLDS}: train={len(train)} test={len(test)}", flush=True)
    oof = pd.concat(outputs, ignore_index=True).sort_values("command_id")
    folds = {str(fold): summarize(oof[oof.fold == fold]) for fold in range(FOLDS)}
    by_variation = {
        variation: summarize(group) for variation, group in oof.groupby("variation_type", sort=True)
    }
    report = {
        "evidence_tier": "post_hoc_internal_group_cross_validation",
        "scope": {"commands": 4200, "semantic_groups": 350, "folds": FOLDS},
        "overall": summarize(oof), "folds": folds, "by_variation_type": by_variation,
        "guardrails": [
            "Every prediction is out-of-fold at the semantic-group level.",
            "All 12 variation families are present in every group's train or OOF rows.",
            "Internal cross-validation after architecture exploration is corroborative, not independent confirmation.",
            "The 900-command validation and locked-test files are not used for prediction in this run.",
        ],
    }
    predictions = OUTPUT / "oof_predictions.csv"
    summary = OUTPUT / "summary.json"
    oof.to_csv(predictions, index=False)
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "plan_sha256": digest(plan_path), "assignments_sha256": digest(assignment_path),
        "predictions_sha256": digest(predictions), "summary_sha256": digest(summary),
        "runner_sha256": digest(Path(__file__)), "locked_test_used": False,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": report["overall"], "colloquial": by_variation["split_specific_colloquial_paraphrase"]}, indent=2))


if __name__ == "__main__":
    main()
