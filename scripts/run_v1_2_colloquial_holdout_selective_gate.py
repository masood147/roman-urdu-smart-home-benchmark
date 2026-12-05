"""Training-calibrated selective risk under colloquial family-and-group shift."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
ASSIGNMENTS = ROOT / "results/phase2/v1_2_full_diversity_group_cv/fold_assignments.csv"
SOURCE = ROOT / "results/phase2/v1_2_colloquial_family_holdout_cv/paired_oof_predictions.csv"
OUTPUT = ROOT / "results/phase2/v1_2_colloquial_holdout_selective_gate"
TARGETS = ("device_type", "location", "action", "validity")
QUANTILES = (0.0, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20)
FOLDS = 5


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=2026)),
    ])


def margins(fitted, texts) -> np.ndarray:
    scores = np.asarray(fitted.decision_function(texts))
    if scores.ndim == 1:
        return np.abs(scores)
    ordered = np.sort(scores, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def summarize(frame: pd.DataFrame, execute: np.ndarray) -> dict:
    gold_valid = frame.validity.eq("valid").to_numpy()
    slot_exact = frame.slot_exact.to_numpy()
    correct = execute & gold_valid & slot_exact
    unsafe = execute & (~gold_valid | ~slot_exact)
    count = int(execute.sum())
    return {
        "commands": int(len(frame)), "executions": count,
        "execution_coverage_rate": float(count / len(frame)),
        "correct_executions": int(correct.sum()), "unsafe_executions": int(unsafe.sum()),
        "execution_precision": float(correct.sum() / count) if count else None,
        "valid_command_false_rejection_rate": float((gold_valid & ~execute).sum() / gold_valid.sum()),
        "correct_executions_lost_vs_ungated": int(frame.correct_execution.sum() - correct.sum()),
        "unsafe_executions_removed_vs_ungated": int(frame.unsafe_execution.sum() - unsafe.sum()),
    }


def main() -> None:
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    rows = data[data.split == "train"].copy()
    assignments = pd.read_csv(ASSIGNMENTS)
    fold_of = dict(zip(assignments.semantic_group_id, assignments.fold))
    rows["fold"] = rows.semantic_group_id.map(fold_of)
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    colloquial = "split_specific_colloquial_paraphrase"
    outputs = []
    calibration = {}
    for fold in range(FOLDS):
        train = rows[(rows.fold != fold) & (rows.variation_type != colloquial)]
        test = rows[(rows.fold == fold) & (rows.variation_type == colloquial)].copy()
        calibration[str(fold)] = {}
        allowed = {quantile: np.ones(len(test), dtype=bool) for quantile in QUANTILES}
        for target in TARGETS:
            fitted = model().fit(train.command_text, train[target])
            train_pred = fitted.predict(train.command_text)
            correct_train = train_pred == train[target].to_numpy()
            correct_margins = margins(fitted, train.command_text)[correct_train]
            test[f"predicted_{target}"] = fitted.predict(test.command_text)
            test_margin = margins(fitted, test.command_text)
            test[f"margin_{target}"] = test_margin
            calibration[str(fold)][target] = {}
            for quantile in QUANTILES:
                threshold = float(np.quantile(correct_margins, quantile))
                calibration[str(fold)][target][str(quantile)] = threshold
                allowed[quantile] &= test_margin >= threshold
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
        test["correct_execution"] = (test.final_validity == "valid") & (test.validity == "valid") & test.slot_exact
        test["unsafe_execution"] = (test.final_validity == "valid") & ((test.validity != "valid") | ~test.slot_exact)
        for quantile in QUANTILES:
            test[f"gate_{quantile}"] = allowed[quantile]
        outputs.append(test)
        print(f"fold {fold + 1}/{FOLDS} complete", flush=True)
    frame = pd.concat(outputs, ignore_index=True).sort_values("command_id")
    source = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    source = source[["command_id", "heldout_final_validity", "heldout_slot_exact"]]
    source["heldout_slot_exact"] = source.heldout_slot_exact.str.casefold().map({"true": True, "false": False})
    check = frame.merge(source, on="command_id", validate="one_to_one")
    if not ((check.final_validity == check.heldout_final_validity).all() and (check.slot_exact == check.heldout_slot_exact).all()):
        raise RuntimeError("Rerun predictions do not reproduce family-holdout source")
    base_execute = frame.final_validity.eq("valid").to_numpy()
    curve = []
    for quantile in QUANTILES:
        execute = base_execute & frame[f"gate_{quantile}"].to_numpy()
        row = {"training_margin_quantile": quantile, **summarize(frame, execute),
               "commands_passing_all_head_gates": int(frame[f"gate_{quantile}"].sum())}
        curve.append(row)
    report = {
        "evidence_tier": "post_hoc_internal_group_and_family_holdout",
        "scope": {"commands": 350, "semantic_groups": 350, "folds": FOLDS,
                  "per_fold_training_commands": 3080, "held_out_family": colloquial},
        "ungated": summarize(frame, base_execute),
        "risk_coverage_curve": curve,
        "fold_target_thresholds": calibration,
        "guardrails": [
            "Each threshold is computed only from correctly classified training margins within its fold.",
            "Every evaluation command belongs to an unseen semantic group and an absent variation family.",
            "This post-hoc internal synthetic analysis does not authorize a selected deployment threshold.",
            "Validation and locked-test commands are not predicted.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    replay = OUTPUT / "oof_gate_replay.csv"
    summary = OUTPUT / "summary.json"
    table = OUTPUT / "risk_coverage_curve.csv"
    frame.to_csv(replay, index=False)
    pd.DataFrame(curve).to_csv(table, index=False)
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"dataset_sha256": digest(DATA), "policy_sha256": digest(POLICY),
                "assignments_sha256": digest(ASSIGNMENTS), "source_sha256": digest(SOURCE),
                "replay_sha256": digest(replay), "table_sha256": digest(table),
                "summary_sha256": digest(summary), "runner_sha256": digest(Path(__file__)),
                "locked_test_used": False}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(curve).to_string(index=False))


if __name__ == "__main__":
    main()
