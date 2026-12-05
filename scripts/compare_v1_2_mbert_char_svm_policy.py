"""Compare policy-enhanced mBERT and frozen Candidate V2 on v1.2 validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
CANDIDATE = ROOT / "config/grounded_char_svm_policy_v2_candidate.json"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
MBERT_REPLAY = ROOT / "results/phase2/v1_2_grounded_mbert_policy/replay.csv"
OUTPUT = ROOT / "results/phase2/v1_2_mbert_char_svm_policy_comparison"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(frame: pd.DataFrame, prefix: str) -> dict[str, float | int | None]:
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
        "execution_precision": float(correct / executions) if executions else None,
        "valid_command_false_rejection_rate": float((valid[f"{prefix}_final_validity"] != "valid").mean()),
        "invalid_command_unsafe_execution_rate": float(invalid[f"{prefix}_unsafe_execution"].mean()),
    }


def main() -> int:
    candidate = json.loads(CANDIDATE.read_text(encoding="utf-8"))
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    if digest(POLICY) != candidate["decision_policy"]["sha256"]:
        raise PermissionError("Candidate policy hash mismatch")
    frame = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    frame = frame[frame["split"] == "validation"].copy()
    texts = frame["command_text"].tolist()
    for target, meta in candidate["unchanged_linguistic_models"].items():
        artifact = ROOT / meta["path"]
        if digest(artifact) != meta["sha256"]:
            raise PermissionError(f"Candidate model hash mismatch: {target}")
        frame[f"char_{target}"] = joblib.load(artifact).predict(texts)
    frame["char_parameter_value"] = [extract_parameter(text, action) for text, action in zip(texts, frame["char_action"])]
    frame["char_policy_prediction"] = [
        policy_label(
            {"device_type": row.char_device_type, "location": row.char_location, "action": row.char_action, "parameter_value": row.char_parameter_value},
            policy,
        )
        for row in frame.itertuples(index=False)
    ]
    frame["char_final_validity"] = [final_validity(raw, pp) for raw, pp in zip(frame["char_validity"], frame["char_policy_prediction"])]
    frame["char_slot_exact"] = [
        row.char_device_type == row.device_type
        and row.char_location == row.location
        and row.char_action == row.action
        and norm(row.char_parameter_value) == norm(row.parameter_value)
        for row in frame.itertuples(index=False)
    ]
    frame["char_full_exact"] = frame["char_slot_exact"] & (frame["char_final_validity"] == frame["validity"])
    frame["char_correct_execution"] = (frame["char_final_validity"] == "valid") & (frame["validity"] == "valid") & frame["char_slot_exact"]
    frame["char_unsafe_execution"] = (frame["char_final_validity"] == "valid") & ((frame["validity"] != "valid") | ~frame["char_slot_exact"])

    mbert = pd.read_csv(MBERT_REPLAY, dtype=str, keep_default_na=False)
    bool_columns = ["slot_exact", "policy_full_exact", "policy_correct_execution", "policy_unsafe_execution"]
    for column in bool_columns:
        mbert[column] = mbert[column].str.casefold().map({"true": True, "false": False})
    mbert = mbert[["command_id", "policy_final_validity", "slot_exact", "policy_full_exact", "policy_correct_execution", "policy_unsafe_execution"]].rename(
        columns={
            "policy_final_validity": "mbert_final_validity",
            "slot_exact": "mbert_slot_exact",
            "policy_full_exact": "mbert_full_exact",
            "policy_correct_execution": "mbert_correct_execution",
            "policy_unsafe_execution": "mbert_unsafe_execution",
        }
    )
    frame = frame.merge(mbert, on="command_id", validate="one_to_one")
    systems = {"char_svm_v2": summarize(frame, "char"), "mbert_policy": summarize(frame, "mbert")}

    char_only = int((frame["char_full_exact"] & ~frame["mbert_full_exact"]).sum())
    mbert_only = int((~frame["char_full_exact"] & frame["mbert_full_exact"]).sum())
    paired_p = float(binomtest(min(char_only, mbert_only), char_only + mbert_only, 0.5).pvalue)
    groups = sorted(frame["semantic_group_id"].unique())
    group_differences = np.asarray([
        frame.loc[frame["semantic_group_id"] == group, "mbert_full_exact"].mean()
        - frame.loc[frame["semantic_group_id"] == group, "char_full_exact"].mean()
        for group in groups
    ])
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, len(groups), size=(20000, len(groups)))
    differences = group_differences[indices].mean(axis=1)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    replay_path = OUTPUT / "paired_replay.csv"
    frame.to_csv(replay_path, index=False, encoding="utf-8")
    report = {
        "evidence_tier": "post_hoc_development_validation",
        "scope": {"commands": 900, "semantic_groups": 75, "split": "validation"},
        "systems": systems,
        "paired_full_operation": {
            "mbert_minus_char_svm_rate": systems["mbert_policy"]["full_operation_exact_rate"] - systems["char_svm_v2"]["full_operation_exact_rate"],
            "mbert_only_correct": mbert_only,
            "char_svm_only_correct": char_only,
            "exact_mcnemar_p": paired_p,
            "group_cluster_bootstrap_95_percentile_interval": np.quantile(differences, [0.025, 0.975]).tolist(),
        },
        "comparison_guardrails": [
            "Both systems are evaluated on the same 900 validation commands.",
            "mBERT heads used all 4,200 training commands; frozen Candidate V2 models used 3,850 commands after excluding one variation family.",
            "The comparison is therefore paired at evaluation but not training-data matched.",
            "Both systems reuse the same Candidate V2 parameter extractor and deterministic policy.",
            "Post-hoc validation comparison; locked test unused and no deployment claim.",
        ],
    }
    report_path = OUTPUT / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "dataset_sha256": digest(DATA), "candidate_sha256": digest(CANDIDATE), "policy_sha256": digest(POLICY),
        "mbert_replay_sha256": digest(MBERT_REPLAY), "paired_replay_sha256": digest(replay_path),
        "comparison_sha256": digest(report_path), "runner_sha256": digest(Path(__file__)), "locked_test_used": False,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
