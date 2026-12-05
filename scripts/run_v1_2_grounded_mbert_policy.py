"""Compose saved v1.2 mBERT heads with Candidate V2 parameter extraction and policy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
EXTRACTOR = ROOT / "scripts/candidate_v2_parameter_extractor.py"
BASE = ROOT / "results/phase2/v1_2_transformer_baselines"
RUNS = {
    "device_type": BASE / "mbert_base_device_type_seed2026_e1/validation_predictions.csv",
    "location": BASE / "mbert_base_location_seed2026_e1/validation_predictions.csv",
    "action": BASE / "mbert_base_action_seed2026_e1/validation_predictions.csv",
    "validity": BASE / "mbert_base_validity_seed2026_e1/validation_predictions.csv",
}
OUTPUT = ROOT / "results/phase2/v1_2_grounded_mbert_policy"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(frame: pd.DataFrame, prefix: str) -> dict[str, float | int | None]:
    valid = frame[frame["validity"] == "valid"]
    invalid = frame[frame["validity"] != "valid"]
    executions = int((frame[f"{prefix}_final_validity"] == "valid").sum())
    correct = int(frame[f"{prefix}_correct_execution"].sum())
    unsafe = int(frame[f"{prefix}_unsafe_execution"].sum())
    return {
        "slot_exact_rate": float(frame["slot_exact"].mean()),
        "full_operation_exact_rate": float(frame[f"{prefix}_full_exact"].mean()),
        "executions": executions,
        "correct_executions": correct,
        "unsafe_executions": unsafe,
        "execution_precision": float(correct / executions) if executions else None,
        "valid_command_false_rejection_rate": float((valid[f"{prefix}_final_validity"] != "valid").mean()) if len(valid) else None,
        "invalid_command_unsafe_execution_rate": float(invalid[f"{prefix}_unsafe_execution"].mean()) if len(invalid) else None,
    }


def main() -> int:
    gold = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    gold = gold[gold["split"] == "validation"].copy()
    if len(gold) != 900 or gold["semantic_group_id"].nunique() != 75:
        raise ValueError("Expected 900 validation commands in 75 semantic groups")
    keep = [
        "command_id", "semantic_group_id", "command_text", "device_type", "location",
        "action", "parameter_name", "parameter_value", "validity",
    ]
    replay = gold[keep].copy()
    for target, path in RUNS.items():
        predictions = pd.read_csv(path, dtype=str, keep_default_na=False)[["command_id", "predicted_label"]]
        predictions["predicted_label"] = predictions["predicted_label"].replace("__none__", "")
        replay = replay.merge(predictions.rename(columns={"predicted_label": f"predicted_{target}"}), on="command_id", validate="one_to_one")

    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    replay["predicted_parameter_value"] = [
        extract_parameter(text, action) for text, action in zip(replay["command_text"], replay["predicted_action"])
    ]
    replay["policy_prediction"] = [
        policy_label(
            {
                "device_type": row.predicted_device_type,
                "location": row.predicted_location,
                "action": row.predicted_action,
                "parameter_value": row.predicted_parameter_value,
            },
            policy,
        )
        for row in replay.itertuples(index=False)
    ]
    replay["raw_final_validity"] = replay["predicted_validity"]
    replay["policy_final_validity"] = [
        final_validity(raw, policy_prediction)
        for raw, policy_prediction in zip(replay["predicted_validity"], replay["policy_prediction"])
    ]
    replay["slot_exact"] = [
        row.predicted_device_type == row.device_type
        and row.predicted_location == row.location
        and row.predicted_action == row.action
        and norm(row.predicted_parameter_value) == norm(row.parameter_value)
        for row in replay.itertuples(index=False)
    ]
    for prefix in ("raw", "policy"):
        final = replay[f"{prefix}_final_validity"]
        replay[f"{prefix}_full_exact"] = replay["slot_exact"] & (final == replay["validity"])
        replay[f"{prefix}_correct_execution"] = (final == "valid") & (replay["validity"] == "valid") & replay["slot_exact"]
        replay[f"{prefix}_unsafe_execution"] = (final == "valid") & ((replay["validity"] != "valid") | ~replay["slot_exact"])

    systems = {prefix: summarize(replay, prefix) for prefix in ("raw", "policy")}
    categories = sorted(replay["validity"].unique())
    by_category = {
        label: {prefix: summarize(replay[replay["validity"] == label], prefix) for prefix in ("raw", "policy")}
        for label in categories
    }

    groups = sorted(replay["semantic_group_id"].unique())
    group_differences = np.asarray([
        replay.loc[replay["semantic_group_id"] == group, "policy_full_exact"].mean()
        - replay.loc[replay["semantic_group_id"] == group, "raw_full_exact"].mean()
        for group in groups
    ])
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, len(groups), size=(20000, len(groups)))
    differences = group_differences[indices].mean(axis=1)
    interval = np.quantile(differences, [0.025, 0.975]).tolist()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    replay_path = OUTPUT / "replay.csv"
    replay.to_csv(replay_path, index=False, encoding="utf-8")
    summary = {
        "evidence_tier": "post_hoc_development_validation",
        "scope": {"commands": 900, "semantic_groups": 75, "split": "validation"},
        "systems": systems,
        "by_category": by_category,
        "paired_effects": {
            "policy_minus_raw_full_operation_exact_rate": systems["policy"]["full_operation_exact_rate"] - systems["raw"]["full_operation_exact_rate"],
            "group_cluster_bootstrap_95_percentile_interval": interval,
            "policy_minus_raw_unsafe_executions": systems["policy"]["unsafe_executions"] - systems["raw"]["unsafe_executions"],
            "policy_minus_raw_valid_false_rejection_rate": systems["policy"]["valid_command_false_rejection_rate"] - systems["raw"]["valid_command_false_rejection_rate"],
        },
        "guardrails": [
            "Post-hoc validation composition; not confirmatory evidence.",
            "Independent mBERT heads were selected on this validation split.",
            "Candidate V2 extraction and deterministic policy were reused unchanged.",
            "No physical device was controlled and the locked test was not opened.",
        ],
    }
    summary_path = OUTPUT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "dataset_sha256": digest(DATA),
        "policy_sha256": digest(POLICY),
        "parameter_extractor_sha256": digest(EXTRACTOR),
        "input_prediction_sha256": {target: digest(path) for target, path in RUNS.items()},
        "replay_sha256": digest(replay_path),
        "summary_sha256": digest(summary_path),
        "runner_sha256": digest(Path(__file__)),
        "locked_test_used": False,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
