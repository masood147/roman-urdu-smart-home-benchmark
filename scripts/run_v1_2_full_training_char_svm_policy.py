"""Training-matched full-diversity char-SVM grounded validation experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
PAIRED = ROOT / "results/phase2/v1_2_mbert_char_svm_policy_comparison/paired_replay.csv"
OUTPUT = ROOT / "results/phase2/v1_2_full_training_char_svm_policy"
TARGETS = ("device_type", "location", "action", "validity")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=2026)),
    ])


def summarize(frame: pd.DataFrame, prefix: str) -> dict:
    valid = frame[frame["validity"] == "valid"]
    invalid = frame[frame["validity"] != "valid"]
    executions = int((frame[f"{prefix}_final_validity"] == "valid").sum())
    correct = int(frame[f"{prefix}_correct_execution"].sum())
    unsafe = int(frame[f"{prefix}_unsafe_execution"].sum())
    return {
        "slot_exact_rate": float(frame[f"{prefix}_slot_exact"].mean()),
        "full_operation_exact_rate": float(frame[f"{prefix}_full_exact"].mean()),
        "executions": executions,
        "correct_executions": correct,
        "unsafe_executions": unsafe,
        "execution_precision": correct / executions if executions else None,
        "valid_command_false_rejection_rate": float((valid[f"{prefix}_final_validity"] != "valid").mean()),
        "invalid_command_unsafe_execution_rate": float(invalid[f"{prefix}_unsafe_execution"].mean()),
    }


def paired_stats(frame: pd.DataFrame, left: str, right: str) -> dict:
    left_only = int((frame[f"{left}_full_exact"] & ~frame[f"{right}_full_exact"]).sum())
    right_only = int((~frame[f"{left}_full_exact"] & frame[f"{right}_full_exact"]).sum())
    groups = sorted(frame["semantic_group_id"].unique())
    group_diff = np.asarray([
        frame.loc[frame["semantic_group_id"] == group, f"{left}_full_exact"].mean()
        - frame.loc[frame["semantic_group_id"] == group, f"{right}_full_exact"].mean()
        for group in groups
    ])
    rng = np.random.default_rng(2026)
    samples = group_diff[rng.integers(0, len(groups), size=(20000, len(groups)))].mean(axis=1)
    return {
        f"{left}_minus_{right}_rate": float(frame[f"{left}_full_exact"].mean() - frame[f"{right}_full_exact"].mean()),
        f"{left}_only_correct": left_only,
        f"{right}_only_correct": right_only,
        "exact_mcnemar_p": float(binomtest(min(left_only, right_only), left_only + right_only, 0.5).pvalue),
        "group_cluster_bootstrap_95_percentile_interval": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def main() -> None:
    all_rows = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    train = all_rows[all_rows["split"] == "train"].copy()
    frame = all_rows[all_rows["split"] == "validation"].copy()
    if len(train) != 4200 or len(frame) != 900 or set(train.semantic_group_id) & set(frame.semantic_group_id):
        raise RuntimeError("Unexpected data shape or semantic-group leakage")
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target_accuracy = {}
    for target in TARGETS:
        model = build_model().fit(train.command_text, train[target])
        frame[f"full_{target}"] = model.predict(frame.command_text)
        target_accuracy[target] = float((frame[f"full_{target}"] == frame[target]).mean())
        joblib.dump(model, OUTPUT / f"{target}.joblib")
    frame["full_parameter_value"] = [
        extract_parameter(text, action) for text, action in zip(frame.command_text, frame.full_action)
    ]
    frame["full_policy_prediction"] = [
        policy_label({"device_type": row.full_device_type, "location": row.full_location,
                      "action": row.full_action, "parameter_value": row.full_parameter_value}, policy)
        for row in frame.itertuples(index=False)
    ]
    frame["full_final_validity"] = [
        final_validity(raw, policy_value)
        for raw, policy_value in zip(frame.full_validity, frame.full_policy_prediction)
    ]
    frame["full_slot_exact"] = [
        row.full_device_type == row.device_type and row.full_location == row.location
        and row.full_action == row.action and norm(row.full_parameter_value) == norm(row.parameter_value)
        for row in frame.itertuples(index=False)
    ]
    frame["full_full_exact"] = frame.full_slot_exact & (frame.full_final_validity == frame.validity)
    frame["full_correct_execution"] = (frame.full_final_validity == "valid") & (frame.validity == "valid") & frame.full_slot_exact
    frame["full_unsafe_execution"] = (frame.full_final_validity == "valid") & ((frame.validity != "valid") | ~frame.full_slot_exact)

    old = pd.read_csv(PAIRED, dtype=str, keep_default_na=False)
    for column in ["char_slot_exact", "char_full_exact", "char_correct_execution", "char_unsafe_execution",
                   "mbert_slot_exact", "mbert_full_exact", "mbert_correct_execution", "mbert_unsafe_execution"]:
        old[column] = old[column].str.casefold().map({"true": True, "false": False})
    old = old[["command_id", "char_final_validity", "char_slot_exact", "char_full_exact",
               "char_correct_execution", "char_unsafe_execution", "mbert_final_validity",
               "mbert_slot_exact", "mbert_full_exact", "mbert_correct_execution", "mbert_unsafe_execution"]]
    frame = frame.merge(old, on="command_id", validate="one_to_one")

    systems = {
        "char_svm_full_4200": summarize(frame, "full"),
        "char_svm_candidate_v2_3850": summarize(frame, "char"),
        "mbert_policy_4200": summarize(frame, "mbert"),
    }
    report = {
        "evidence_tier": "post_hoc_development_validation",
        "scope": {"train_commands": 4200, "validation_commands": 900, "validation_groups": 75},
        "full_char_svm_target_accuracy": target_accuracy,
        "systems": systems,
        "paired_full_vs_candidate_v2": paired_stats(frame, "full", "char"),
        "paired_full_vs_mbert": paired_stats(frame, "full", "mbert"),
        "by_variation_type": {
            variation: {name: summarize(group, prefix) for name, prefix in
                        [("char_svm_full_4200", "full"), ("char_svm_candidate_v2_3850", "char"), ("mbert_policy_4200", "mbert")]}
            for variation, group in frame.groupby("variation_type", sort=True)
        },
        "guardrails": [
            "Post-hoc exploratory validation experiment designed after inspecting prior validation errors.",
            "No validation command is included in training and semantic-group overlap is zero.",
            "The locked test is not read or predicted.",
            "The training-matched char-SVM and mBERT conditions both use all 4,200 training commands.",
        ],
    }
    replay = OUTPUT / "replay.csv"
    summary = OUTPUT / "summary.json"
    frame.to_csv(replay, index=False, encoding="utf-8")
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "dataset_sha256": digest(DATA), "policy_sha256": digest(POLICY),
        "source_paired_replay_sha256": digest(PAIRED), "replay_sha256": digest(replay),
        "summary_sha256": digest(summary), "runner_sha256": digest(Path(__file__)),
        "model_hashes": {target: digest(OUTPUT / f"{target}.joblib") for target in TARGETS},
        "locked_test_used": False,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
