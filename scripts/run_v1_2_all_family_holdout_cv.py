"""Leave each variation family out under five-fold semantic-group CV."""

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
OUTPUT = ROOT / "results/phase2/v1_2_all_family_holdout_cv"
TARGETS = ("device_type", "location", "action", "validity")
FOLDS = 5


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=2026)),
    ])


def metrics(frame: pd.DataFrame, prefix: str) -> dict:
    execute = frame[f"{prefix}_final_validity"].eq("valid")
    correct = frame[f"{prefix}_correct_execution"]
    unsafe = frame[f"{prefix}_unsafe_execution"]
    valid = frame.validity.eq("valid")
    executions = int(execute.sum())
    return {
        "commands": int(len(frame)), "slot_exact_rate": float(frame[f"{prefix}_slot_exact"].mean()),
        "full_operation_exact_rate": float(frame[f"{prefix}_full_exact"].mean()),
        "executions": executions, "correct_executions": int(correct.sum()), "unsafe_executions": int(unsafe.sum()),
        "execution_precision": float(correct.sum() / executions) if executions else None,
        "valid_command_false_rejection_rate": float((valid & ~execute).sum() / valid.sum()),
    }


def main() -> None:
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    rows = data[data.split == "train"].copy()
    assignments = pd.read_csv(ASSIGNMENTS)
    fold_of = dict(zip(assignments.semantic_group_id, assignments.fold))
    rows["fold"] = rows.semantic_group_id.map(fold_of)
    variations = sorted(rows.variation_type.unique())
    if len(rows) != 4200 or len(variations) != 12 or rows.fold.isna().any():
        raise RuntimeError("Unexpected experiment scope")
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    in_family = pd.read_csv(IN_FAMILY, dtype=str, keep_default_na=False)
    for column in ["slot_exact", "full_exact", "correct_execution", "unsafe_execution"]:
        in_family[column] = in_family[column].str.casefold().map({"true": True, "false": False})
    in_family = in_family[["command_id", "final_validity", "slot_exact", "full_exact", "correct_execution", "unsafe_execution"]].rename(
        columns={column: f"infamily_{column}" for column in ["final_validity", "slot_exact", "full_exact", "correct_execution", "unsafe_execution"]}
    )
    all_outputs = []
    for variation_index, variation in enumerate(variations, start=1):
        family_outputs = []
        for fold in range(FOLDS):
            train = rows[(rows.fold != fold) & (rows.variation_type != variation)]
            test = rows[(rows.fold == fold) & (rows.variation_type == variation)].copy()
            if len(train) != 3080 or len(test) != 70 or set(train.semantic_group_id) & set(test.semantic_group_id):
                raise RuntimeError(f"Unexpected scope: {variation} fold {fold}")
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
            family_outputs.append(test)
        family = pd.concat(family_outputs, ignore_index=True).merge(in_family, on="command_id", validate="one_to_one")
        all_outputs.append(family)
        print(f"family {variation_index}/{len(variations)} complete: {variation}", flush=True)
    frame = pd.concat(all_outputs, ignore_index=True).sort_values(["variation_type", "command_id"])
    results = {}
    rng = np.random.default_rng(2026)
    for variation, group in frame.groupby("variation_type", sort=True):
        held_only = int((group.heldout_full_exact & ~group.infamily_full_exact).sum())
        in_only = int((~group.heldout_full_exact & group.infamily_full_exact).sum())
        differences = group.groupby("semantic_group_id").apply(
            lambda g: float(g.heldout_full_exact.mean() - g.infamily_full_exact.mean()), include_groups=False
        ).to_numpy()
        samples = differences[rng.integers(0, len(differences), size=(20000, len(differences)))].mean(axis=1)
        results[variation] = {
            "family_held_out": metrics(group, "heldout"), "same_family_group_cv": metrics(group, "infamily"),
            "heldout_minus_infamily_full_exact_rate": float(group.heldout_full_exact.mean() - group.infamily_full_exact.mean()),
            "heldout_only_correct": held_only, "infamily_only_correct": in_only,
            "exact_mcnemar_p": float(binomtest(min(held_only, in_only), held_only + in_only, 0.5).pvalue),
            "semantic_group_bootstrap_95_percentile_interval": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    report = {
        "evidence_tier": "post_hoc_internal_group_and_family_holdout",
        "scope": {"families": 12, "paired_commands_per_family": 350, "total_family_holdout_predictions": 4200,
                  "semantic_groups": 350, "folds": FOLDS, "per_fold_training_commands": 3080},
        "results": results,
        "guardrails": [
            "Each condition excludes both the evaluated semantic groups and the evaluated variation family from training.",
            "All 12 family outcomes are reported; no family was selected after scoring.",
            "This is internal controlled-synthetic evidence, not natural-user or independent test evidence.",
            "Validation and locked-test commands are not predicted.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    replay = OUTPUT / "paired_oof_predictions.csv"
    summary = OUTPUT / "summary.json"
    table = OUTPUT / "family_summary.csv"
    frame.to_csv(replay, index=False)
    pd.DataFrame([{"variation_type": key, **value["family_held_out"],
                   "same_family_full_operation_exact_rate": value["same_family_group_cv"]["full_operation_exact_rate"],
                   "exactness_difference": value["heldout_minus_infamily_full_exact_rate"]}
                  for key, value in results.items()]).to_csv(table, index=False)
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"dataset_sha256": digest(DATA), "policy_sha256": digest(POLICY),
                "assignments_sha256": digest(ASSIGNMENTS), "in_family_oof_sha256": digest(IN_FAMILY),
                "replay_sha256": digest(replay), "table_sha256": digest(table), "summary_sha256": digest(summary),
                "runner_sha256": digest(Path(__file__)), "locked_test_used": False}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(pd.read_csv(table).to_string(index=False))


if __name__ == "__main__":
    main()
