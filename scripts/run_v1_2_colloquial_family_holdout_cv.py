"""Paired group CV with the colloquial phrase family absent from training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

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
ASSIGNMENTS = ROOT / "results/phase2/v1_2_full_diversity_group_cv/fold_assignments.csv"
IN_FAMILY = ROOT / "results/phase2/v1_2_full_diversity_group_cv/oof_predictions.csv"
OUTPUT = ROOT / "results/phase2/v1_2_colloquial_family_holdout_cv"
TARGETS = ("device_type", "location", "action", "validity")
FOLDS = 5


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=2026)),
    ])


def summarize(frame: pd.DataFrame, prefix: str) -> dict:
    execute = frame[f"{prefix}_final_validity"].eq("valid")
    correct = frame[f"{prefix}_correct_execution"]
    unsafe = frame[f"{prefix}_unsafe_execution"]
    valid = frame.validity.eq("valid")
    executions = int(execute.sum())
    return {
        "commands": int(len(frame)),
        "slot_exact_rate": float(frame[f"{prefix}_slot_exact"].mean()),
        "full_operation_exact_rate": float(frame[f"{prefix}_full_exact"].mean()),
        "executions": executions, "correct_executions": int(correct.sum()),
        "unsafe_executions": int(unsafe.sum()),
        "execution_precision": float(correct.sum() / executions) if executions else None,
        "valid_command_false_rejection_rate": float((valid & ~execute).sum() / valid.sum()),
    }


def main() -> None:
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    rows = data[data.split == "train"].copy()
    assignments = pd.read_csv(ASSIGNMENTS, dtype={"semantic_group_id": str, "fold": int})
    fold_of = dict(zip(assignments.semantic_group_id, assignments.fold))
    rows["fold"] = rows.semantic_group_id.map(fold_of)
    if rows.fold.isna().any() or len(rows) != 4200:
        raise RuntimeError("Assignment mismatch")
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    outputs = []
    colloquial = "split_specific_colloquial_paraphrase"
    for fold in range(FOLDS):
        train = rows[(rows.fold != fold) & (rows.variation_type != colloquial)]
        test = rows[(rows.fold == fold) & (rows.variation_type == colloquial)].copy()
        if len(train) != 3080 or len(test) != 70 or set(train.semantic_group_id) & set(test.semantic_group_id):
            raise RuntimeError(f"Unexpected fold scope: {fold}")
        for target in TARGETS:
            fitted = model().fit(train.command_text, train[target])
            test[f"heldout_{target}"] = fitted.predict(test.command_text)
        test["heldout_parameter_value"] = [
            extract_parameter(text, action) for text, action in zip(test.command_text, test.heldout_action)
        ]
        test["heldout_policy"] = [
            policy_label({"device_type": row.heldout_device_type, "location": row.heldout_location,
                          "action": row.heldout_action, "parameter_value": row.heldout_parameter_value}, policy)
            for row in test.itertuples(index=False)
        ]
        test["heldout_final_validity"] = [
            final_validity(raw, pp) for raw, pp in zip(test.heldout_validity, test.heldout_policy)
        ]
        test["heldout_slot_exact"] = [
            row.heldout_device_type == row.device_type and row.heldout_location == row.location
            and row.heldout_action == row.action and norm(row.heldout_parameter_value) == norm(row.parameter_value)
            for row in test.itertuples(index=False)
        ]
        test["heldout_full_exact"] = test.heldout_slot_exact & (test.heldout_final_validity == test.validity)
        test["heldout_correct_execution"] = (test.heldout_final_validity == "valid") & (test.validity == "valid") & test.heldout_slot_exact
        test["heldout_unsafe_execution"] = (test.heldout_final_validity == "valid") & ((test.validity != "valid") | ~test.heldout_slot_exact)
        outputs.append(test)
        print(f"fold {fold + 1}/{FOLDS}: train={len(train)} test={len(test)}", flush=True)
    frame = pd.concat(outputs, ignore_index=True).sort_values("command_id")

    in_family = pd.read_csv(IN_FAMILY, dtype=str, keep_default_na=False)
    in_family = in_family[in_family.variation_type == colloquial].copy()
    for column in ["slot_exact", "full_exact", "correct_execution", "unsafe_execution"]:
        in_family[column] = in_family[column].str.casefold().map({"true": True, "false": False})
    in_family = in_family[["command_id", "final_validity", "slot_exact", "full_exact", "correct_execution", "unsafe_execution"]].rename(
        columns={column: f"infamily_{column}" for column in ["final_validity", "slot_exact", "full_exact", "correct_execution", "unsafe_execution"]}
    )
    frame = frame.merge(in_family, on="command_id", validate="one_to_one")
    held_only = int((frame.heldout_full_exact & ~frame.infamily_full_exact).sum())
    in_only = int((~frame.heldout_full_exact & frame.infamily_full_exact).sum())
    group_diff = frame.groupby("semantic_group_id").apply(
        lambda g: float(g.heldout_full_exact.mean() - g.infamily_full_exact.mean()), include_groups=False
    ).to_numpy()
    rng = np.random.default_rng(2026)
    samples = group_diff[rng.integers(0, len(group_diff), size=(20000, len(group_diff)))].mean(axis=1)
    report = {
        "evidence_tier": "post_hoc_internal_group_and_family_holdout",
        "scope": {"evaluation_commands": 350, "semantic_groups": 350, "folds": FOLDS,
                  "per_fold_training_commands": 3080, "held_out_variation": colloquial},
        "family_held_out": summarize(frame, "heldout"),
        "same_family_group_cv": summarize(frame, "infamily"),
        "paired_difference": {
            "heldout_minus_infamily_full_exact_rate": float(frame.heldout_full_exact.mean() - frame.infamily_full_exact.mean()),
            "heldout_only_correct": held_only, "infamily_only_correct": in_only,
            "exact_mcnemar_p": float(binomtest(min(held_only, in_only), held_only + in_only, 0.5).pvalue),
            "semantic_group_bootstrap_95_percentile_interval": np.quantile(samples, [0.025, 0.975]).tolist(),
        },
        "guardrails": [
            "Both evaluated predictions are out-of-fold by semantic group.",
            "The family-held-out condition removes every colloquial-family command from each fold's training data.",
            "This is internal synthetic cross-validation, not natural-user or independent test evidence.",
            "Validation and locked-test commands are not predicted.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    replay = OUTPUT / "paired_oof_predictions.csv"
    summary = OUTPUT / "summary.json"
    frame.to_csv(replay, index=False)
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "dataset_sha256": digest(DATA), "policy_sha256": digest(POLICY),
        "assignments_sha256": digest(ASSIGNMENTS), "in_family_oof_sha256": digest(IN_FAMILY),
        "replay_sha256": digest(replay), "summary_sha256": digest(summary),
        "runner_sha256": digest(Path(__file__)), "locked_test_used": False,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
