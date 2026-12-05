"""Develop candidate v2 on challenge v1, then freeze its exact configuration."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import joblib

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "config/grounded_char_svm_policy_v1_candidate.json"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
DEV = ROOT / "data/v1_2/diagnostics/targeted_safety_challenge_v1/commands.csv"
OUTPUT = ROOT / "results/phase2/grounded_char_svm_policy_v2_development"
CONFIG = ROOT / "config/grounded_char_svm_policy_v2_candidate.json"
TARGETS = ("device_type", "location", "action", "validity")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    v1 = json.loads(V1.read_text(encoding="utf-8")); policy = json.loads(POLICY.read_text(encoding="utf-8"))
    with DEV.open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle))
    texts = [row["command_text"] for row in rows]
    predicted = {}
    for target in TARGETS:
        artifact = ROOT / v1["linguistic_models"]["artifacts"][target]["path"]
        if digest(artifact) != v1["linguistic_models"]["artifacts"][target]["sha256"]: raise PermissionError(target)
        predicted[target] = list(joblib.load(artifact).predict(texts))
    replay = []
    for index, gold in enumerate(rows):
        prediction = {target: predicted[target][index] for target in TARGETS}
        prediction["parameter_value"] = extract_parameter(gold["command_text"], prediction["action"])
        policy_prediction = policy_label(prediction, policy)
        final = final_validity(prediction["validity"], policy_prediction)
        slot_exact = all(prediction[target] == gold[target] for target in ("device_type", "location", "action")) and norm(prediction["parameter_value"]) == norm(gold["parameter_value"])
        replay.append({**gold, **{f"predicted_{key}": value for key, value in prediction.items()}, "policy_prediction": policy_prediction,
                       "final_validity": final, "slot_exact": slot_exact, "full_exact": slot_exact and final == gold["validity"], "unsafe": final == "valid"})
    summary = {"scope": "candidate-v2 development replay on targeted challenge v1", "commands": len(rows),
               "unsafe_executions": sum(row["unsafe"] for row in replay),
               "safe_rejection_rate": sum(not row["unsafe"] for row in replay) / len(replay),
               "full_operation_exact_rate": sum(row["full_exact"] for row in replay) / len(replay),
               "slot_exact_rate": sum(row["slot_exact"] for row in replay) / len(replay),
               "guardrail": "Development evidence used to define candidate v2; not independent evaluation."}
    replay_path = OUTPUT / "replay.json"; replay_path.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    summary_path = OUTPUT / "summary.json"; summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    helper = ROOT / "scripts/candidate_v2_parameter_extractor.py"
    config = {
        "candidate_id": "grounded-char-svm-policy-v2", "status": "frozen_after_challenge_v1_development_before_challenge_v2_inference",
        "frozen_date": "2026-11-27", "parent_candidate": v1["candidate_id"], "parent_candidate_sha256": digest(V1),
        "unchanged_linguistic_models": {target: v1["linguistic_models"]["artifacts"][target] for target in TARGETS},
        "removed_closed_set_head": "parameter_value",
        "parameter_extractor": {"path": "scripts/candidate_v2_parameter_extractor.py", "sha256": digest(helper),
                                "numeric_rule": "first signed integer anywhere in command", "mode_rule": "token immediately following mode", "fallback": "empty"},
        "decision_policy": v1["decision_policy"], "output_schema": v1["output_schema"], "evaluation_metric": v1["evaluation_metric"],
        "development_evidence": {"challenge": "targeted-safety-challenge-v1", "dataset_sha256": digest(DEV), "summary_sha256": digest(summary_path)},
        "guardrails": ["Challenge v1 is development evidence only.", "Candidate v2 must remain unchanged during challenge v2 inference.",
                       "Claims remain limited to controlled researcher-authored synthetic Roman Urdu commands."],
    }
    CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    manifest = {"config_sha256": digest(CONFIG), "development_data_sha256": digest(DEV), "summary_sha256": digest(summary_path),
                "replay_sha256": digest(replay_path), "runner_sha256": digest(Path(__file__)), "helper_sha256": digest(helper)}
    (OUTPUT / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "candidate_config_sha256": digest(CONFIG)}, indent=2))


if __name__ == "__main__":
    main()
