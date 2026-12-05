"""Evaluate training-calibrated confidence gates for full-diversity char-SVM."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
BASE_REPLAY = ROOT / "results/phase2/v1_2_full_training_char_svm_policy/replay.csv"
MODEL_DIR = ROOT / "results/phase2/v1_2_full_training_char_svm_policy"
OUTPUT = ROOT / "results/phase2/v1_2_full_char_svm_selective_gate"
TARGETS = ("device_type", "location", "action", "validity")
QUANTILES = (0.0, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def margins(model, texts) -> np.ndarray:
    scores = np.asarray(model.decision_function(texts))
    if scores.ndim == 1:
        return np.abs(scores)
    ordered = np.sort(scores, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def metrics(frame: pd.DataFrame, allowed: np.ndarray) -> dict:
    base_exec = frame["full_final_validity"].eq("valid").to_numpy()
    execute = base_exec & allowed
    gold_valid = frame["validity"].eq("valid").to_numpy()
    slot_exact = frame["full_slot_exact"].to_numpy()
    correct = execute & gold_valid & slot_exact
    unsafe = execute & (~gold_valid | ~slot_exact)
    valid_total = int(gold_valid.sum())
    invalid_total = int((~gold_valid).sum())
    executions = int(execute.sum())
    return {
        "executions": executions,
        "execution_coverage_rate": float(executions / len(frame)),
        "correct_executions": int(correct.sum()),
        "unsafe_executions": int(unsafe.sum()),
        "execution_precision": float(correct.sum() / executions) if executions else None,
        "valid_command_false_rejection_rate": float((gold_valid & ~execute).sum() / valid_total),
        "invalid_command_unsafe_execution_rate": float((~gold_valid & unsafe).sum() / invalid_total),
        "correct_executions_lost_vs_ungated": int(frame["full_correct_execution"].sum() - correct.sum()),
        "unsafe_executions_removed_vs_ungated": int(frame["full_unsafe_execution"].sum() - unsafe.sum()),
    }


def main() -> None:
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    train = data[data["split"] == "train"].copy()
    validation = data[data["split"] == "validation"].copy()
    replay = pd.read_csv(BASE_REPLAY, dtype=str, keep_default_na=False)
    for column in ["full_slot_exact", "full_correct_execution", "full_unsafe_execution"]:
        replay[column] = replay[column].str.casefold().map({"true": True, "false": False})
    frame = validation.merge(
        replay[["command_id", "full_final_validity", "full_slot_exact", "full_correct_execution", "full_unsafe_execution"]],
        on="command_id", validate="one_to_one",
    )
    if len(train) != 4200 or len(frame) != 900 or set(train.semantic_group_id) & set(frame.semantic_group_id):
        raise RuntimeError("Unexpected split or semantic-group leakage")

    train_margins = {}
    validation_margins = {}
    calibration_counts = {}
    model_hashes = {}
    for target in TARGETS:
        path = MODEL_DIR / f"{target}.joblib"
        model = joblib.load(path)
        train_pred = model.predict(train.command_text)
        correct = train_pred == train[target].to_numpy()
        all_train_margins = margins(model, train.command_text)
        train_margins[target] = all_train_margins[correct]
        validation_margins[target] = margins(model, validation.command_text)
        calibration_counts[target] = int(correct.sum())
        model_hashes[target] = digest(path)

    rows = []
    threshold_map = {}
    for quantile in QUANTILES:
        thresholds = {
            target: float(np.quantile(train_margins[target], quantile)) for target in TARGETS
        }
        allowed = np.ones(len(frame), dtype=bool)
        for target in TARGETS:
            allowed &= validation_margins[target] >= thresholds[target]
        result = metrics(frame, allowed)
        result["training_margin_quantile"] = quantile
        result["commands_passing_confidence_gate"] = int(allowed.sum())
        result["all_command_gate_pass_rate"] = float(allowed.mean())
        rows.append(result)
        threshold_map[str(quantile)] = thresholds

    colloquial = frame["variation_type"].eq("split_specific_colloquial_paraphrase").to_numpy()
    subgroup = {}
    for quantile in QUANTILES:
        thresholds = threshold_map[str(quantile)]
        allowed = np.ones(len(frame), dtype=bool)
        for target in TARGETS:
            allowed &= validation_margins[target] >= thresholds[target]
        subgroup[str(quantile)] = {
            "colloquial": metrics(frame.loc[colloquial].reset_index(drop=True), allowed[colloquial]),
            "standard_11": metrics(frame.loc[~colloquial].reset_index(drop=True), allowed[~colloquial]),
        }

    report = {
        "evidence_tier": "post_hoc_development_validation",
        "scope": {"training_commands": 4200, "validation_commands": 900, "semantic_groups": 75},
        "calibration": {
            "source": "correctly classified training commands only",
            "margin": "top-1 minus top-2 LinearSVC decision score per head",
            "rule": "execute only if all four head margins meet their training-derived thresholds",
            "correct_training_counts": calibration_counts,
            "quantiles": list(QUANTILES),
            "thresholds": threshold_map,
        },
        "risk_coverage_curve": rows,
        "subgroup_curve": subgroup,
        "guardrails": [
            "Threshold values use training margins only; validation labels do not calibrate thresholds.",
            "The quantile grid and analysis are post-hoc exploratory because earlier validation errors motivated the gate.",
            "No single operating point is promoted from this validation curve.",
            "The locked test is not read or predicted.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    curve_path = OUTPUT / "risk_coverage_curve.csv"
    report_path = OUTPUT / "summary.json"
    pd.DataFrame(rows).to_csv(curve_path, index=False)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "dataset_sha256": digest(DATA), "base_replay_sha256": digest(BASE_REPLAY),
        "model_hashes": model_hashes, "curve_sha256": digest(curve_path),
        "summary_sha256": digest(report_path), "runner_sha256": digest(Path(__file__)),
        "locked_test_used": False,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
