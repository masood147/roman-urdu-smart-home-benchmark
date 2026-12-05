"""Verify pure-NumPy frozen-model predictions against a saved sklearn replay."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from frozen_sklearn_numpy_runtime import FrozenCharTfidfLinearSVC


ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "results/phase2/v1_2_mbert_char_svm_policy_comparison/paired_replay.csv"
MODEL_DIR = ROOT / "results/phase2/validation_robustness_v1_grounded_char_svm"
TARGETS = ("device_type", "location", "action", "validity")


def main() -> int:
    frame = pd.read_csv(REPLAY, dtype=str, keep_default_na=False)
    details = {}
    all_match = True
    for target in TARGETS:
        model = FrozenCharTfidfLinearSVC.from_joblib(MODEL_DIR / f"{target}.joblib")
        predicted = model.predict(frame["command_text"].tolist())
        saved_column = f"char_{target}"
        matches = int((predicted == frame[saved_column].to_numpy()).sum())
        details[target] = {"rows": len(frame), "matches": matches, "match_rate": matches / len(frame)}
        all_match = all_match and matches == len(frame)
    result = {
        "replay": str(REPLAY.relative_to(ROOT)),
        "commands": len(frame),
        "targets": details,
        "all_predictions_exactly_reproduced": all_match,
    }
    output = ROOT / "results/human_external_validation/numpy_runtime_equivalence.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
