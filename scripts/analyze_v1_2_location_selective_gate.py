"""Targeted location-confidence gate under colloquial family shift."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "results/phase2/v1_2_colloquial_holdout_selective_gate/oof_gate_replay.csv"
SOURCE = ROOT / "results/phase2/v1_2_colloquial_holdout_selective_gate/summary.json"
OUTPUT = ROOT / "results/phase2/v1_2_location_selective_gate"
HEADS = ("device_type", "location", "action", "validity")
SCALES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(frame: pd.DataFrame, execute: pd.Series) -> dict:
    gold_valid = frame.validity.eq("valid")
    correct = execute & gold_valid & frame.slot_exact
    unsafe = execute & (~gold_valid | ~frame.slot_exact)
    count = int(execute.sum())
    return {
        "executions": count, "correct_executions": int(correct.sum()),
        "unsafe_executions": int(unsafe.sum()),
        "execution_precision": float(correct.sum() / count) if count else None,
        "valid_command_false_rejection_rate": float((gold_valid & ~execute).sum() / gold_valid.sum()),
        "correct_executions_lost_vs_ungated": int(frame.correct_execution.sum() - correct.sum()),
        "unsafe_executions_removed_vs_ungated": int(frame.unsafe_execution.sum() - unsafe.sum()),
    }


def main() -> None:
    frame = pd.read_csv(REPLAY, dtype=str, keep_default_na=False)
    for column in ["slot_exact", "correct_execution", "unsafe_execution"]:
        frame[column] = frame[column].str.casefold().map({"true": True, "false": False})
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    base = frame.final_validity.eq("valid")
    head_ablation = {}
    for head in HEADS:
        passed = pd.Series([
            float(row[f"margin_{head}"]) >= source["fold_target_thresholds"][str(row["fold"])][head]["0.0"]
            for _, row in frame.iterrows()
        ], index=frame.index)
        head_ablation[head] = metrics(frame, base & passed)
    location_ratio = pd.Series([
        float(row.margin_location) / source["fold_target_thresholds"][str(row["fold"])]["location"]["0.0"]
        for _, row in frame.iterrows()
    ], index=frame.index)
    curve = []
    for scale in SCALES:
        result = metrics(frame, base & (location_ratio >= scale))
        curve.append({"fraction_of_minimum_correct_training_location_margin": scale, **result})
    report = {
        "evidence_tier": "post_hoc_internal_group_and_family_holdout",
        "scope": {"commands": 350, "semantic_groups": 350, "held_out_family": "split_specific_colloquial_paraphrase"},
        "ungated": metrics(frame, base),
        "minimum_training_margin_single_head_ablation": head_ablation,
        "location_margin_fraction_curve": curve,
        "guardrails": [
            "The location head was selected after component-error analysis; this is post-hoc diagnostic evidence.",
            "Thresholds are fixed fractions of each fold's minimum correctly classified training location margin; evaluation labels do not set thresholds.",
            "The complete curve is reported and no operating point is promoted as independently confirmed.",
            "Validation and locked-test commands are not used.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = OUTPUT / "summary.json"
    table = OUTPUT / "location_risk_coverage_curve.csv"
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(curve).to_csv(table, index=False)
    manifest = {"source_replay_sha256": digest(REPLAY), "source_summary_sha256": digest(SOURCE),
                "summary_sha256": digest(summary), "curve_sha256": digest(table),
                "runner_sha256": digest(Path(__file__)), "locked_test_used": False}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"head_ablation": head_ablation, "location_curve": curve}, indent=2))


if __name__ == "__main__":
    main()
