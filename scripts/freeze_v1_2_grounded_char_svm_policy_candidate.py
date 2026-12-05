"""Freeze the post-hoc grounded character-SVM policy architecture for future use."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
MODEL_DIR = ROOT / "results/phase2/validation_robustness_v1_grounded_char_svm"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
CONFIG = ROOT / "config/grounded_char_svm_policy_v1_candidate.json"
FREEZE_DIR = ROOT / "results/phase2/grounded_char_svm_policy_v1_candidate_freeze"
TARGETS = ("device_type", "location", "action", "parameter_value", "validity")


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    with DEV.open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle))
    train = [r for r in rows if r["split"] == "train" and r["variation_type"] != "split_specific_colloquial_paraphrase"]
    if len(train) != 3850 or len({r["semantic_group_id"] for r in train}) != 350:
        raise RuntimeError("Frozen training scope mismatch")
    models = {}
    for target in TARGETS:
        path = MODEL_DIR / f"{target}.joblib"
        if not path.is_file(): raise FileNotFoundError(path)
        models[target] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                          "sha256": digest(path), "bytes": path.stat().st_size}
    candidate = {
        "candidate_id": "grounded-char-svm-policy-v1",
        "status": "frozen_post_hoc_candidate_no_independent_confirmation",
        "frozen_date": str(date.today()),
        "data_scope": {
            "development_file": str(DEV.relative_to(ROOT)).replace("\\", "/"),
            "development_sha256": digest(DEV), "training_split": "train",
            "included_variations": ["canonical", "compact_spelling", "polite", "urdu_lexical", "english_dominant", "reordered", "courteous_suffix", "conversational_request", "modal_question", "discourse_marker", "spoken_emphasis"],
            "excluded_variation": "split_specific_colloquial_paraphrase",
            "training_commands": 3850, "training_semantic_groups": 350,
            "protected_test_read": False,
        },
        "linguistic_models": {
            "targets": list(TARGETS), "artifacts": models,
            "feature_extractor": {"type": "TfidfVectorizer", "analyzer": "char", "ngram_range": [3, 5], "lowercase": True, "min_df": 2},
            "classifier": {"type": "LinearSVC", "class_weight": "balanced", "random_state": 2026},
        },
        "decision_policy": {
            "path": str(POLICY.relative_to(ROOT)).replace("\\", "/"), "sha256": digest(POLICY),
            "rule_order": ["preserve predicted ambiguous or malformed", "require complete device/location/action", "inventory device-location check", "device capability check", "parameter allowed-value check", "otherwise valid"],
            "parameter_normalization": "trim + casefold; parse signed integer when possible",
        },
        "output_schema": {"device_type": "canonical label", "location": "canonical label", "action": "canonical label", "parameter_value": "canonical value or empty", "validity": "valid|ambiguous|unavailable_device|unsupported_action|invalid_parameter|malformed"},
        "evaluation_metric": "exact device_type, location, action, normalized parameter_value, and final validity",
        "guardrails": [
            "This candidate was composed after validation outcomes and is not confirmatory.",
            "No remaining held-out test data may be consumed to validate or tune this candidate.",
            "Any future evaluation must freeze its dataset and protocol before inference.",
            "Claims remain limited to controlled researcher-authored synthetic Roman Urdu commands.",
            "Any architecture, preprocessing, model, or policy change creates a new candidate version.",
        ],
    }
    CONFIG.write_text(json.dumps(candidate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {"freeze_id": "grounded-char-svm-policy-v1-freeze-1", "status": candidate["status"],
                "candidate_config": str(CONFIG.relative_to(ROOT)).replace("\\", "/"),
                "candidate_config_sha256": digest(CONFIG), "development_sha256": digest(DEV),
                "policy_sha256": digest(POLICY), "model_hashes": {target: value["sha256"] for target, value in models.items()},
                "combined_model_bytes": sum(value["bytes"] for value in models.values()),
                "independent_confirmation_completed": False, "held_out_authorization": False,
                "runner_sha256": digest(Path(__file__))}
    manifest_path = FREEZE_DIR / "freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    audit = {"passed": digest(CONFIG) == manifest["candidate_config_sha256"]
             and all(digest(ROOT / models[t]["path"]) == manifest["model_hashes"][t] for t in TARGETS)
             and digest(POLICY) == manifest["policy_sha256"],
             "training_commands": len(train), "training_groups": len({r["semantic_group_id"] for r in train}),
             "models": len(models), "protected_test_read": False, "independent_confirmation_completed": False}
    (FREEZE_DIR / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"config": str(CONFIG), "manifest": str(manifest_path), **audit}, indent=2))


if __name__ == "__main__": main()
