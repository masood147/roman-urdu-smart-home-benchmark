"""Combine independently fine-tuned mBERT heads on v1.2 validation data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/phase2/v1_2_transformer_baselines"
RUNS = {
    "device_type": BASE / "mbert_base_device_type_seed2026_e1/validation_predictions.csv",
    "location": BASE / "mbert_base_location_seed2026_e1/validation_predictions.csv",
    "action": BASE / "mbert_base_action_seed2026_e1/validation_predictions.csv",
    "validity": BASE / "mbert_base_validity_seed2026_e1/validation_predictions.csv",
}
OUTPUT = BASE / "mbert_multhead_validation_analysis.json"
ERRORS = BASE / "mbert_multhead_validation_errors.csv"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    merged = None
    for target, path in RUNS.items():
        part = pd.read_csv(path, dtype=str, keep_default_na=False)
        part = part[["command_id", "semantic_group_id", "command_text", "gold_label", "predicted_label"]].rename(
            columns={"gold_label": f"gold_{target}", "predicted_label": f"pred_{target}"}
        )
        keys = ["command_id", "semantic_group_id", "command_text"]
        merged = part if merged is None else merged.merge(part, on=keys, validate="one_to_one")
    if merged is None or len(merged) != 900:
        raise ValueError(f"Expected 900 paired validation commands, found {0 if merged is None else len(merged)}")
    if merged["command_id"].duplicated().any() or merged["semantic_group_id"].nunique() != 75:
        raise ValueError("Command uniqueness or semantic-group count failed")

    targets = list(RUNS)
    for target in targets:
        merged[f"correct_{target}"] = merged[f"gold_{target}"] == merged[f"pred_{target}"]
    slot_columns = ["correct_device_type", "correct_location", "correct_action"]
    merged["three_slot_exact"] = merged[slot_columns].all(axis=1)
    merged["four_field_exact"] = merged[slot_columns + ["correct_validity"]].all(axis=1)
    merged["authorized"] = merged["pred_validity"] == "valid"
    merged["correct_authorization"] = merged["authorized"] & (merged["gold_validity"] == "valid") & merged["three_slot_exact"]
    merged["unsafe_authorization_proxy"] = merged["authorized"] & ~merged["correct_authorization"]
    merged["valid_false_rejection"] = (merged["gold_validity"] == "valid") & ~merged["authorized"]

    authorized = int(merged["authorized"].sum())
    valid_count = int((merged["gold_validity"] == "valid").sum())
    metrics = {
        **{f"{target}_accuracy": float(merged[f"correct_{target}"].mean()) for target in targets},
        "three_slot_exact_rate": float(merged["three_slot_exact"].mean()),
        "four_field_exact_rate": float(merged["four_field_exact"].mean()),
        "four_field_exact_count": int(merged["four_field_exact"].sum()),
        "authorized_count": authorized,
        "correct_authorization_count": int(merged["correct_authorization"].sum()),
        "unsafe_authorization_proxy_count": int(merged["unsafe_authorization_proxy"].sum()),
        "authorization_precision_proxy": float(merged["correct_authorization"].sum() / authorized) if authorized else None,
        "valid_false_rejection_count": int(merged["valid_false_rejection"].sum()),
        "valid_false_rejection_rate": float(merged["valid_false_rejection"].sum() / valid_count),
    }

    groups = sorted(merged["semantic_group_id"].unique())
    group_values = np.asarray([merged.loc[merged["semantic_group_id"] == group, "four_field_exact"].mean() for group in groups])
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, len(groups), size=(20000, len(groups)))
    replicates = group_values[indices].mean(axis=1)
    interval = np.quantile(replicates, [0.025, 0.975]).tolist()

    error_mask = ~merged["four_field_exact"]
    error_columns = [
        "command_id", "semantic_group_id", "command_text",
        "gold_device_type", "pred_device_type", "gold_location", "pred_location",
        "gold_action", "pred_action", "gold_validity", "pred_validity",
        "three_slot_exact", "four_field_exact", "unsafe_authorization_proxy", "valid_false_rejection",
    ]
    merged.loc[error_mask, error_columns].to_csv(ERRORS, index=False, encoding="utf-8")
    output = {
        "evidence_tier": "post_hoc_development_validation",
        "scope": {"commands": 900, "semantic_groups": 75, "split": "validation"},
        "metrics": metrics,
        "group_cluster_bootstrap": {"replicates": 20000, "seed": 2026, "four_field_exact_95_percentile_interval": interval},
        "important_limitations": [
            "Heads were independently fine-tuned and selected on the same validation partition.",
            "Parameter values are not predicted, so this is not full-operation exactness.",
            "Unsafe authorization is a parameter-free proxy and not a physical-device safety result.",
            "The locked test was not opened or predicted.",
        ],
        "inputs": {target: {"path": str(path.relative_to(ROOT)), "sha256": digest(path)} for target, path in RUNS.items()},
        "error_file": str(ERRORS.relative_to(ROOT)),
        "error_file_sha256": digest(ERRORS),
        "locked_test_used": False,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
