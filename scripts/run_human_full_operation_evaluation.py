"""Run frozen char-SVM systems on the finalized de-identified human gold dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label
from frozen_sklearn_numpy_runtime import FrozenCharTfidfLinearSVC


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "config/virtual_home_v1_0_candidate.json"
CANDIDATE_CONFIG = ROOT / "config/grounded_char_svm_policy_v2_candidate.json"
FULL_DIR = ROOT / "results/phase2/v1_2_full_training_char_svm_policy"
FULL_MANIFEST = FULL_DIR / "manifest.json"
TARGETS = ("device_type", "location", "action", "validity")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_mcnemar(left: int, right: int) -> float:
    total = left + right
    if total == 0:
        return 1.0
    extreme = min(left, right)
    return min(1.0, 2 * sum(math.comb(total, i) for i in range(extreme + 1)) / (2 ** total))


def load_systems():
    candidate = json.loads(CANDIDATE_CONFIG.read_text(encoding="utf-8"))
    full_manifest = json.loads(FULL_MANIFEST.read_text(encoding="utf-8"))
    systems = {"candidate_v2_3850": {}, "full_diversity_4200": {}}
    for target in TARGETS:
        item = candidate["unchanged_linguistic_models"][target]
        candidate_path = ROOT / item["path"]
        if digest(candidate_path) != item["sha256"]:
            raise RuntimeError(f"Candidate hash mismatch: {target}")
        systems["candidate_v2_3850"][target] = FrozenCharTfidfLinearSVC.from_joblib(candidate_path)
        full_path = FULL_DIR / f"{target}.joblib"
        if digest(full_path) != full_manifest["model_hashes"][target]:
            raise RuntimeError(f"Full-diversity hash mismatch: {target}")
        systems["full_diversity_4200"][target] = FrozenCharTfidfLinearSVC.from_joblib(full_path)
    return systems


def add_predictions(frame: pd.DataFrame, prefix: str, models, policy) -> None:
    texts = frame["raw_command_text"].tolist()
    for target, model in models.items():
        frame[f"{prefix}_{target}"] = model.predict(texts)
    frame[f"{prefix}_parameter_value"] = [extract_parameter(text, action) for text, action in zip(texts, frame[f"{prefix}_action"])]
    frame[f"{prefix}_policy_validity"] = [policy_label({
        "device_type": row[f"{prefix}_device_type"], "location": row[f"{prefix}_location"],
        "action": row[f"{prefix}_action"], "parameter_value": row[f"{prefix}_parameter_value"]}, policy)
        for _, row in frame.iterrows()]
    frame[f"{prefix}_final_validity"] = [final_validity(raw, policy_value) for raw, policy_value in zip(frame[f"{prefix}_validity"], frame[f"{prefix}_policy_validity"])]
    frame[f"{prefix}_slot_exact"] = [
        row[f"{prefix}_device_type"] == row["device_type"]
        and row[f"{prefix}_location"] == row["location"]
        and row[f"{prefix}_action"] == row["action"]
        and norm(row[f"{prefix}_parameter_value"]) == norm(row["parameter_value"])
        for _, row in frame.iterrows()
    ]
    frame[f"{prefix}_full_exact"] = frame[f"{prefix}_slot_exact"] & frame[f"{prefix}_final_validity"].eq(frame["validity"])


def metrics(frame: pd.DataFrame, prefix: str) -> dict:
    execute = frame[f"{prefix}_final_validity"].eq("valid")
    valid = frame["validity"].eq("valid")
    correct_execute = execute & valid & frame[f"{prefix}_slot_exact"]
    unsafe = execute & (~valid | ~frame[f"{prefix}_slot_exact"])
    invalid = ~valid
    return {
        "commands": len(frame),
        "slot_exact_rate": float(frame[f"{prefix}_slot_exact"].mean()),
        "full_operation_exact_rate": float(frame[f"{prefix}_full_exact"].mean()),
        "validity_accuracy": float(frame[f"{prefix}_final_validity"].eq(frame["validity"]).mean()),
        "executions": int(execute.sum()),
        "correct_executions": int(correct_execute.sum()),
        "unsafe_executions": int(unsafe.sum()),
        "execution_precision": float(correct_execute.sum() / execute.sum()) if execute.sum() else None,
        "invalid_command_unsafe_rate": float(unsafe[invalid].mean()) if invalid.sum() else None,
        "valid_command_false_rejection_rate": float((~execute[valid]).mean()) if valid.sum() else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    gold_path, output = args.gold_csv.resolve(), args.output_dir.resolve()
    frame = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
    required = {"command_id", "participant_code", "raw_command_text", "validity", "device_type", "location", "action", "parameter_value"}
    if not required.issubset(frame.columns) or frame.empty:
        raise RuntimeError("Final gold schema is incomplete")
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    systems = load_systems()
    add_predictions(frame, "v2", systems["candidate_v2_3850"], policy)
    add_predictions(frame, "full", systems["full_diversity_4200"], policy)
    v2_correct, full_correct = frame["v2_full_exact"], frame["full_full_exact"]
    v2_only = int((v2_correct & ~full_correct).sum())
    full_only = int((~v2_correct & full_correct).sum())
    report = {
        "experiment_id": "human-full-operation-external-v1",
        "commands": len(frame),
        "participants": int(frame["participant_code"].nunique()),
        "systems": {"candidate_v2_3850": metrics(frame, "v2"), "full_diversity_4200": metrics(frame, "full")},
        "paired_full_operation": {
            "candidate_v2_only_correct": v2_only,
            "full_diversity_only_correct": full_only,
            "exact_mcnemar_p": exact_mcnemar(v2_only, full_only),
        },
        "guardrails": [
            "Models and policy are frozen; no human command was used for training or tuning.",
            "Claims are limited to the collected population, ontology, scenarios, and annotation protocol.",
            "Physical deployment safety is not evaluated.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    replay_path, summary_path = output / "replay.csv", output / "summary.json"
    frame.to_csv(replay_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"gold_sha256": digest(gold_path), "replay_sha256": digest(replay_path), "summary_sha256": digest(summary_path), "runner_sha256": digest(Path(__file__))}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
