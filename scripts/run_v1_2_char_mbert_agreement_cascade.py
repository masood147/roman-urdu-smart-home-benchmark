"""Evaluate label-blind mBERT agreement rescue after a char-SVM confidence gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from candidate_v2_parameter_extractor import norm


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
CHAR_REPLAY = ROOT / "results/phase2/v1_2_full_training_char_svm_policy/replay.csv"
MBERT_REPLAY = ROOT / "results/phase2/v1_2_grounded_mbert_policy/replay.csv"
MODEL_DIR = ROOT / "results/phase2/v1_2_full_training_char_svm_policy"
OUTPUT = ROOT / "results/phase2/v1_2_char_mbert_agreement_cascade"
TARGETS = ("device_type", "location", "action", "validity")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def margins(model, texts) -> np.ndarray:
    scores = np.asarray(model.decision_function(texts))
    if scores.ndim == 1:
        return np.abs(scores)
    ordered = np.sort(scores, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def evaluate(frame: pd.DataFrame, execute: np.ndarray, prefix: str) -> dict:
    gold_valid = frame.validity.eq("valid").to_numpy()
    slot_exact = frame.full_slot_exact.to_numpy()
    correct = execute & gold_valid & slot_exact
    unsafe = execute & (~gold_valid | ~slot_exact)
    colloquial = frame.variation_type.eq("split_specific_colloquial_paraphrase").to_numpy()

    def subset(mask: np.ndarray) -> dict:
        count = int(execute[mask].sum())
        good = int(correct[mask].sum())
        bad = int(unsafe[mask].sum())
        valid_count = int(gold_valid[mask].sum())
        return {
            "commands": int(mask.sum()), "executions": count,
            "correct_executions": good, "unsafe_executions": bad,
            "execution_precision": good / count if count else None,
            "valid_command_false_rejection_rate": float((gold_valid[mask] & ~execute[mask]).sum() / valid_count),
        }

    return {
        "system": prefix,
        "overall": subset(np.ones(len(frame), dtype=bool)),
        "colloquial": subset(colloquial),
        "standard_11": subset(~colloquial),
    }


def main() -> None:
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    train = data[data.split == "train"].copy()
    validation = data[data.split == "validation"].copy()
    char = pd.read_csv(CHAR_REPLAY, dtype=str, keep_default_na=False)
    mbert = pd.read_csv(MBERT_REPLAY, dtype=str, keep_default_na=False)
    for column in ["full_slot_exact", "full_correct_execution", "full_unsafe_execution"]:
        char[column] = char[column].str.casefold().map({"true": True, "false": False})
    frame = validation.merge(
        char[["command_id", "full_device_type", "full_location", "full_action", "full_parameter_value",
              "full_final_validity", "full_slot_exact", "full_correct_execution", "full_unsafe_execution"]],
        on="command_id", validate="one_to_one",
    ).merge(
        mbert[["command_id", "predicted_device_type", "predicted_location", "predicted_action",
               "predicted_parameter_value", "policy_final_validity"]],
        on="command_id", validate="one_to_one",
    )
    if len(train) != 4200 or len(frame) != 900 or set(train.semantic_group_id) & set(frame.semantic_group_id):
        raise RuntimeError("Unexpected split or leakage")

    gate = np.ones(len(frame), dtype=bool)
    thresholds = {}
    model_hashes = {}
    for target in TARGETS:
        path = MODEL_DIR / f"{target}.joblib"
        model = joblib.load(path)
        train_pred = model.predict(train.command_text)
        correct = train_pred == train[target].to_numpy()
        threshold = float(margins(model, train.command_text)[correct].min())
        thresholds[target] = threshold
        gate &= margins(model, validation.command_text) >= threshold
        model_hashes[target] = digest(path)

    char_valid = frame.full_final_validity.eq("valid").to_numpy()
    mbert_valid = frame.policy_final_validity.eq("valid").to_numpy()
    base_execute = char_valid & gate
    low_confidence = char_valid & ~gate
    device_agree = frame.full_device_type.eq(frame.predicted_device_type).to_numpy()
    location_agree = frame.full_location.eq(frame.predicted_location).to_numpy()
    action_agree = frame.full_action.eq(frame.predicted_action).to_numpy()
    parameter_agree = np.asarray([
        norm(a) == norm(b) for a, b in zip(frame.full_parameter_value, frame.predicted_parameter_value)
    ])
    rules = {
        "confidence_gate_only": base_execute,
        "rescue_all_slots_agree": base_execute | (low_confidence & mbert_valid & device_agree & location_agree & action_agree & parameter_agree),
        "rescue_device_action_parameter_agree": base_execute | (low_confidence & mbert_valid & device_agree & action_agree & parameter_agree),
        "rescue_validity_consensus_only": base_execute | (low_confidence & mbert_valid),
    }
    results = [evaluate(frame, execute, name) for name, execute in rules.items()]
    rescue_counts = {
        name: int((execute & ~base_execute).sum()) for name, execute in rules.items()
    }
    report = {
        "evidence_tier": "post_hoc_development_validation",
        "scope": {"commands": 900, "semantic_groups": 75, "locked_test_used": False},
        "confidence_thresholds": thresholds,
        "cascade_rule": "Low-confidence char-SVM execution may be restored only through the stated mBERT-policy agreement rule.",
        "results": results,
        "rescued_execution_counts": rescue_counts,
        "guardrails": [
            "Rules use predictions and training-calibrated margins only; gold validation labels are used only for evaluation.",
            "The cascade family is post-hoc exploratory and no operating point is independently confirmed.",
            "Agreement between two models is not independent verification because both use the same synthetic training corpus and policy.",
            "The locked test is not read or predicted.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = OUTPUT / "summary.json"
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    replay = frame[["command_id", "semantic_group_id", "variation_type", "validity", "full_slot_exact"]].copy()
    for name, execute in rules.items():
        replay[f"{name}_execute"] = execute
    replay.to_csv(OUTPUT / "replay.csv", index=False)
    manifest = {
        "dataset_sha256": digest(DATA), "char_replay_sha256": digest(CHAR_REPLAY),
        "mbert_replay_sha256": digest(MBERT_REPLAY), "summary_sha256": digest(summary),
        "model_hashes": model_hashes, "runner_sha256": digest(Path(__file__)), "locked_test_used": False,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
