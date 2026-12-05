"""Nested colloquial-family augmentation curve under semantic-group CV."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
ASSIGNMENTS = ROOT / "results/phase2/v1_2_full_diversity_group_cv/fold_assignments.csv"
OUTPUT = ROOT / "results/phase2/v1_2_colloquial_augmentation_curve"
TARGETS = ("device_type", "location", "action", "validity")
FRACTIONS = (0.0, 0.1, 0.25, 0.5, 1.0)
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
    execute = frame.final_validity.eq("valid")
    correct = frame.correct_execution
    unsafe = frame.unsafe_execution
    gold_valid = frame.validity.eq("valid")
    count = int(execute.sum())
    return {
        "commands": int(len(frame)), "slot_exact_rate": float(frame.slot_exact.mean()),
        "full_operation_exact_rate": float(frame.full_exact.mean()),
        "executions": count, "correct_executions": int(correct.sum()), "unsafe_executions": int(unsafe.sum()),
        "execution_precision": float(correct.sum() / count) if count else None,
        "valid_command_false_rejection_rate": float((gold_valid & ~execute).sum() / gold_valid.sum()),
    }


def main() -> None:
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    rows = data[data.split == "train"].copy()
    assignments = pd.read_csv(ASSIGNMENTS)
    fold_of = dict(zip(assignments.semantic_group_id, assignments.fold))
    rows["fold"] = rows.semantic_group_id.map(fold_of)
    colloquial = "split_specific_colloquial_paraphrase"
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    outputs = []
    selection_manifest = {}
    for fold in range(FOLDS):
        eligible_groups = sorted(rows.loc[rows.fold != fold, "semantic_group_id"].unique())
        random.Random(SEED + fold).shuffle(eligible_groups)
        selection_manifest[str(fold)] = {}
        test = rows[(rows.fold == fold) & (rows.variation_type == colloquial)].copy()
        for fraction in FRACTIONS:
            selected_count = round(len(eligible_groups) * fraction)
            selected = set(eligible_groups[:selected_count])
            standard = rows[(rows.fold != fold) & (rows.variation_type != colloquial)]
            added = rows[(rows.fold != fold) & (rows.variation_type == colloquial) & rows.semantic_group_id.isin(selected)]
            train = pd.concat([standard, added], ignore_index=True)
            if set(train.semantic_group_id) & set(test.semantic_group_id):
                raise RuntimeError("Semantic-group leakage")
            prediction = test.copy()
            for target in TARGETS:
                fitted = model().fit(train.command_text, train[target])
                prediction[f"predicted_{target}"] = fitted.predict(test.command_text)
            prediction["predicted_parameter_value"] = [
                extract_parameter(text, action) for text, action in zip(prediction.command_text, prediction.predicted_action)
            ]
            prediction["policy_prediction"] = [
                policy_label({"device_type": row.predicted_device_type, "location": row.predicted_location,
                              "action": row.predicted_action, "parameter_value": row.predicted_parameter_value}, policy)
                for row in prediction.itertuples(index=False)
            ]
            prediction["final_validity"] = [
                final_validity(raw, pp) for raw, pp in zip(prediction.predicted_validity, prediction.policy_prediction)
            ]
            prediction["slot_exact"] = [
                row.predicted_device_type == row.device_type and row.predicted_location == row.location
                and row.predicted_action == row.action and norm(row.predicted_parameter_value) == norm(row.parameter_value)
                for row in prediction.itertuples(index=False)
            ]
            prediction["full_exact"] = prediction.slot_exact & (prediction.final_validity == prediction.validity)
            prediction["correct_execution"] = (prediction.final_validity == "valid") & (prediction.validity == "valid") & prediction.slot_exact
            prediction["unsafe_execution"] = (prediction.final_validity == "valid") & ((prediction.validity != "valid") | ~prediction.slot_exact)
            prediction["augmentation_fraction"] = fraction
            prediction["augmentation_groups"] = selected_count
            prediction["training_commands"] = len(train)
            outputs.append(prediction)
            selection_manifest[str(fold)][str(fraction)] = {
                "selected_groups": sorted(selected), "selected_group_count": selected_count,
                "training_commands": int(len(train)),
            }
        print(f"fold {fold + 1}/{FOLDS} complete", flush=True)
    frame = pd.concat(outputs, ignore_index=True).sort_values(["augmentation_fraction", "command_id"])
    curve = []
    folds = {}
    for fraction, group in frame.groupby("augmentation_fraction", sort=True):
        fraction_key = str(float(fraction))
        curve.append({"augmentation_fraction": float(fraction),
                      "augmentation_groups_per_fold": int(group.augmentation_groups.iloc[0]),
                      "training_commands_per_fold": int(group.training_commands.iloc[0]),
                      **summarize(group)})
        folds[fraction_key] = {str(fold): summarize(part) for fold, part in group.groupby("fold", sort=True)}
    report = {
        "evidence_tier": "post_hoc_internal_semantic_group_cross_validation",
        "scope": {"evaluation_commands_per_fraction": 350, "semantic_groups": 350, "folds": FOLDS,
                  "fractions": list(FRACTIONS), "target_family": colloquial},
        "curve": curve, "fold_metrics": folds,
        "selection": "Nested deterministic random ordering of the 280 eligible training groups in each fold.",
        "guardrails": [
            "Evaluation groups are excluded from every training condition.",
            "Fractions add examples from the same controlled colloquial family, so this measures sample efficiency, not transfer to a new family.",
            "The curve was motivated after family-shift analysis and is post-hoc internal evidence.",
            "Validation and locked-test commands are not predicted.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    replay = OUTPUT / "oof_predictions.csv"
    summary = OUTPUT / "summary.json"
    table = OUTPUT / "augmentation_curve.csv"
    selection = OUTPUT / "selection_manifest.json"
    frame.to_csv(replay, index=False)
    pd.DataFrame(curve).to_csv(table, index=False)
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    selection.write_text(json.dumps(selection_manifest, indent=2) + "\n", encoding="utf-8")
    manifest = {"dataset_sha256": digest(DATA), "policy_sha256": digest(POLICY),
                "assignments_sha256": digest(ASSIGNMENTS), "selection_sha256": digest(selection),
                "replay_sha256": digest(replay), "curve_sha256": digest(table),
                "summary_sha256": digest(summary), "runner_sha256": digest(Path(__file__)),
                "locked_test_used": False}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(curve).to_string(index=False))


if __name__ == "__main__":
    main()
