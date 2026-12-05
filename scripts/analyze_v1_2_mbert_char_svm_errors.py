"""Diagnose paired grounded mBERT versus Candidate V2 errors on validation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PAIRED = ROOT / "results/phase2/v1_2_mbert_char_svm_policy_comparison/paired_replay.csv"
MBERT = ROOT / "results/phase2/v1_2_grounded_mbert_policy/replay.csv"
OUTPUT = ROOT / "results/phase2/v1_2_mbert_char_svm_policy_comparison"


def rates(frame: pd.DataFrame) -> dict:
    return {
        "commands": int(len(frame)),
        "char_full_exact": float(frame["char_full_exact"].mean()),
        "mbert_full_exact": float(frame["mbert_full_exact"].mean()),
        "difference_mbert_minus_char": float(
            frame["mbert_full_exact"].mean() - frame["char_full_exact"].mean()
        ),
        "char_unsafe": int(frame["char_unsafe_execution"].sum()),
        "mbert_unsafe": int(frame["mbert_unsafe_execution"].sum()),
    }


def main() -> None:
    paired = pd.read_csv(PAIRED, keep_default_na=False)
    mbert = pd.read_csv(MBERT, keep_default_na=False)
    component_cols = [
        "command_id", "predicted_device_type", "predicted_location",
        "predicted_action", "predicted_validity", "predicted_parameter_value",
    ]
    frame = paired.merge(mbert[component_cols], on="command_id", validate="one_to_one")
    for system, fields in {
        "char": ["device_type", "location", "action", "validity", "parameter_value"],
        "mbert": ["device_type", "location", "action", "validity", "parameter_value"],
    }.items():
        for field in fields:
            pred = f"char_{field}" if system == "char" else f"predicted_{field}"
            gold = field
            frame[f"{system}_{field}_correct"] = (
                frame[pred].astype(str) == frame[gold].astype(str)
            )

    def grouped(column: str) -> dict:
        return {
            str(key): rates(group)
            for key, group in frame.groupby(column, dropna=False, sort=True)
        }

    component_accuracy = {}
    for system in ["char", "mbert"]:
        component_accuracy[system] = {
            field: float(frame[f"{system}_{field}_correct"].mean())
            for field in ["device_type", "location", "action", "validity", "parameter_value"]
        }

    char_only = frame[frame["char_full_exact"] & ~frame["mbert_full_exact"]].copy()
    mbert_only = frame[frame["mbert_full_exact"] & ~frame["char_full_exact"]].copy()
    analysis = {
        "evidence_tier": "post_hoc_development_validation",
        "overall": rates(frame),
        "component_accuracy": component_accuracy,
        "by_validity": grouped("validity"),
        "by_variation_type": grouped("variation_type"),
        "paired_disagreements": {
            "char_only_correct": int(len(char_only)),
            "mbert_only_correct": int(len(mbert_only)),
        },
        "guardrail": "Diagnostic error analysis on the same validation outcomes; not independent confirmation.",
    }
    (OUTPUT / "error_analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    cols = [
        "command_id", "semantic_group_id", "command_text", "variation_type", "validity",
        "device_type", "location", "action", "parameter_value",
        "predicted_device_type", "predicted_location", "predicted_action",
        "predicted_validity", "predicted_parameter_value", "mbert_unsafe_execution",
    ]
    char_only[cols].to_csv(OUTPUT / "char_svm_only_correct.csv", index=False)
    mbert_only[cols].to_csv(OUTPUT / "mbert_only_correct.csv", index=False)
    print(json.dumps(analysis, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
