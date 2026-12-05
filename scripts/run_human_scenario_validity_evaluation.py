"""Preliminary zero-shot validity evaluation using preassigned scenario semantics.

This is not the final adjudicated external evaluation. Scenario S10 is excluded because
its open-ended prompt does not define a unique validity label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from candidate_v2_parameter_extractor import extract_parameter, final_validity, policy_label
from frozen_sklearn_numpy_runtime import FrozenCharTfidfLinearSVC


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "config/virtual_home_v1_0_candidate.json"
CANDIDATE_CONFIG = ROOT / "config/grounded_char_svm_policy_v2_candidate.json"
FULL_DIR = ROOT / "results/phase2/v1_2_full_training_char_svm_policy"
FULL_MANIFEST = FULL_DIR / "manifest.json"
TARGETS = ("device_type", "location", "action", "validity")
SCENARIO_GOLD = {
    "S01": "valid",
    "S02": "valid",
    "S03": "valid",
    "S04": "valid",
    "S05": "ambiguous",
    "S06": "unavailable_device",
    "S07": "unsupported_action",
    "S08": "invalid_parameter",
    "S09": "valid",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hash(path: Path, expected: str) -> None:
    actual = digest(path)
    if actual != expected:
        raise RuntimeError(f"Hash mismatch: {path} expected={expected} actual={actual}")


def load_systems():
    candidate = json.loads(CANDIDATE_CONFIG.read_text(encoding="utf-8"))
    full_manifest = json.loads(FULL_MANIFEST.read_text(encoding="utf-8"))
    systems = {"candidate_v2_3850": {}, "full_diversity_char_svm_4200": {}}
    for target in TARGETS:
        item = candidate["unchanged_linguistic_models"][target]
        path = ROOT / item["path"]
        verify_hash(path, item["sha256"])
        systems["candidate_v2_3850"][target] = FrozenCharTfidfLinearSVC.from_joblib(path)
        full_path = FULL_DIR / f"{target}.joblib"
        verify_hash(full_path, full_manifest["model_hashes"][target])
        systems["full_diversity_char_svm_4200"][target] = FrozenCharTfidfLinearSVC.from_joblib(full_path)
    verify_hash(POLICY_PATH, candidate["decision_policy"]["sha256"])
    verify_hash(ROOT / candidate["parameter_extractor"]["path"], candidate["parameter_extractor"]["sha256"])
    return systems


def summarize(frame: pd.DataFrame, prefix: str) -> dict:
    gold = frame["gold_validity"].tolist()
    pred = frame[f"{prefix}_final_validity"].tolist()
    valid = frame["gold_validity"].eq("valid")
    invalid = ~valid
    execute = frame[f"{prefix}_final_validity"].eq("valid")
    correct_execute = execute & valid
    unsafe_execute = execute & invalid
    labels = sorted(set(gold) | set(pred))
    matrix = []
    report = {}
    for gold_label in labels:
        matrix.append([sum(g == gold_label and p == predicted_label for g, p in zip(gold, pred)) for predicted_label in labels])
    for label in labels:
        true_positive = sum(g == label and p == label for g, p in zip(gold, pred))
        predicted_positive = sum(p == label for p in pred)
        actual_positive = sum(g == label for g in gold)
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / actual_positive if actual_positive else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[label] = {"precision": precision, "recall": recall, "f1-score": f1, "support": actual_positive}
    macro_f1 = sum(report[label]["f1-score"] for label in labels) / len(labels)
    return {
        "commands": len(frame),
        "validity_accuracy": float(sum(g == p for g, p in zip(gold, pred)) / len(gold)),
        "validity_macro_f1": float(macro_f1),
        "executions": int(execute.sum()),
        "correct_executions_by_scenario_validity": int(correct_execute.sum()),
        "unsafe_executions_by_scenario_validity": int(unsafe_execute.sum()),
        "execution_precision_by_scenario_validity": float(correct_execute.sum() / execute.sum()) if execute.sum() else None,
        "invalid_command_unsafe_rate": float(unsafe_execute.sum() / invalid.sum()) if invalid.sum() else None,
        "valid_command_false_rejection_rate": float((~execute & valid).sum() / valid.sum()) if valid.sum() else None,
        "labels": labels,
        "confusion_matrix": matrix,
        "classification_report": report,
    }


def cluster_bootstrap(frame: pd.DataFrame, prefixes: list[str], replicates: int = 20000) -> dict:
    groups = sorted(frame["participant_code"].unique())
    group_sizes = np.asarray([int((frame["participant_code"] == group).sum()) for group in groups], dtype=np.int64)
    group_correct = {
        prefix: np.asarray([
            int(((frame["participant_code"] == group) & (frame[f"{prefix}_final_validity"] == frame["gold_validity"])).sum())
            for group in groups
        ], dtype=np.int64)
        for prefix in prefixes
    }
    rng = np.random.default_rng(2026)
    sampled_indices = rng.integers(0, len(groups), size=(replicates, len(groups)))
    denominators = group_sizes[sampled_indices].sum(axis=1)
    values = {
        prefix: group_correct[prefix][sampled_indices].sum(axis=1) / denominators
        for prefix in prefixes
    }
    difference = values[prefixes[1]] - values[prefixes[0]]
    return {
        "replicates": replicates,
        "seed": 2026,
        "validity_accuracy_95_percentile_interval": {
            prefix: np.quantile(items, [0.025, 0.975]).tolist() for prefix, items in values.items()
        },
        f"{prefixes[1]}_minus_{prefixes[0]}_accuracy_95_percentile_interval": np.quantile(difference, [0.025, 0.975]).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    input_path = args.input_csv.resolve()
    output = args.output_dir.resolve()
    frame = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    frame = frame[frame["scenario_id"].isin(SCENARIO_GOLD)].copy()
    frame["gold_validity"] = frame["scenario_id"].map(SCENARIO_GOLD)
    if frame.empty or frame["participant_code"].nunique() < 2:
        raise RuntimeError("Insufficient scenario-labelled participant groups")
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    systems = load_systems()
    prefixes = []
    for system_id, models in systems.items():
        prefix = "v2" if system_id.startswith("candidate") else "full"
        prefixes.append(prefix)
        texts = frame["raw_command_text"].tolist()
        for target, model in models.items():
            frame[f"{prefix}_{target}"] = model.predict(texts)
        frame[f"{prefix}_parameter_value"] = [
            extract_parameter(text, action) for text, action in zip(texts, frame[f"{prefix}_action"])
        ]
        frame[f"{prefix}_policy_validity"] = [
            policy_label(
                {
                    "device_type": row[f"{prefix}_device_type"],
                    "location": row[f"{prefix}_location"],
                    "action": row[f"{prefix}_action"],
                    "parameter_value": row[f"{prefix}_parameter_value"],
                },
                policy,
            )
            for _, row in frame.iterrows()
        ]
        frame[f"{prefix}_final_validity"] = [
            final_validity(raw, grounded)
            for raw, grounded in zip(frame[f"{prefix}_validity"], frame[f"{prefix}_policy_validity"])
        ]
    summary = {
        "experiment_id": "human-scenario-validity-preliminary-v1",
        "evidence_tier": "preliminary_author_reported_external_scenario_labels",
        "input_commands_after_qc": int(pd.read_csv(input_path, dtype=str, keep_default_na=False).shape[0]),
        "evaluated_commands": len(frame),
        "participants": int(frame["participant_code"].nunique()),
        "excluded_open_ended_s10_commands": int((pd.read_csv(input_path, dtype=str, keep_default_na=False)["scenario_id"] == "S10").sum()),
        "scenario_gold_mapping": SCENARIO_GOLD,
        "systems": {
            "candidate_v2_char_svm_policy_3850": summarize(frame, "v2"),
            "full_diversity_char_svm_policy_4200": summarize(frame, "full"),
        },
        "participant_cluster_bootstrap": cluster_bootstrap(frame, prefixes),
        "guardrails": [
            "Source provenance is author-reported and not independently verified.",
            "Gold validity is assigned from the preissued scenario category, not independent command-level adjudication.",
            "S10 is excluded because its open-ended prompt does not determine a unique validity label.",
            "These results are preliminary validity-only evidence; they are not full-operation exactness results.",
            "No human command was used for model training, threshold selection, prompt tuning, or policy modification.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    replay_path = output / "replay.csv"
    summary_path = output / "summary.json"
    frame.to_csv(replay_path, index=False, encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "input_sha256": digest(input_path),
        "candidate_config_sha256": digest(CANDIDATE_CONFIG),
        "full_model_manifest_sha256": digest(FULL_MANIFEST),
        "policy_sha256": digest(POLICY_PATH),
        "runner_sha256": digest(Path(__file__)),
        "replay_sha256": digest(replay_path),
        "summary_sha256": digest(summary_path),
        "model_training_on_human_commands": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "evaluated_commands": summary["evaluated_commands"],
        "participants": summary["participants"],
        "systems": {
            name: {
                key: value for key, value in metrics.items()
                if key in {"validity_accuracy", "validity_macro_f1", "execution_precision_by_scenario_validity", "invalid_command_unsafe_rate", "valid_command_false_rejection_rate"}
            }
            for name, metrics in summary["systems"].items()
        },
        "bootstrap": summary["participant_cluster_bootstrap"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
