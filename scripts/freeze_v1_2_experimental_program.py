"""Freeze the complete v1.2 synthetic experimental evidence before manuscript rebuild."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/phase2/final_experimental_freeze_v1_2"
REGISTRY = ROOT / "results/phase2/experiment_registry_v1_2/experiment_registry.json"
REGISTRY_AUDIT = ROOT / "results/phase2/experiment_registry_v1_2/audit.json"
DATA_FREEZE = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/freeze_manifest.json"
CORE_ARTIFACTS = {
    "registry": REGISTRY,
    "registry_audit": REGISTRY_AUDIT,
    "dataset_freeze": DATA_FREEZE,
    "grounded_mbert": ROOT / "results/phase2/v1_2_grounded_mbert_policy/summary.json",
    "mbert_char_svm_comparison": ROOT / "results/phase2/v1_2_mbert_char_svm_policy_comparison/comparison.json",
    "full_training_char_svm": ROOT / "results/phase2/v1_2_full_training_char_svm_policy/summary.json",
    "selective_gate": ROOT / "results/phase2/v1_2_full_char_svm_selective_gate/summary.json",
    "all_family_holdout": ROOT / "results/phase2/v1_2_all_family_holdout_cv/summary.json",
    "family_statistics": ROOT / "results/phase2/v1_2_all_family_holdout_statistics/statistics.json",
    "family_error_taxonomy": ROOT / "results/phase2/v1_2_family_holdout_error_taxonomy/error_taxonomy.json",
    "location_gate": ROOT / "results/phase2/v1_2_location_selective_gate/summary.json",
    "augmentation_curve": ROOT / "results/phase2/v1_2_colloquial_augmentation_curve/summary.json",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    audit = json.loads(REGISTRY_AUDIT.read_text(encoding="utf-8"))
    if not audit["passed"] or audit["experiments"] != 58 or len(registry["experiments"]) != 58:
        raise RuntimeError("Expected a passing 58-experiment registry")
    missing = [str(path) for path in CORE_ARTIFACTS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    freeze = {
        "freeze_id": "roman-urdu-smart-home-v1.2-experimental-program-freeze-1",
        "freeze_date": str(date.today()),
        "status": "experimental_program_complete_for_controlled_synthetic_scope",
        "registered_experiments": 58,
        "evidence_tiers": audit["tier_counts"],
        "dataset_scope": {
            "commands": 6000, "semantic_groups": 500,
            "train": {"commands": 4200, "semantic_groups": 350},
            "validation": {"commands": 900, "semantic_groups": 75},
            "locked_test": {"commands": 900, "semantic_groups": 75},
            "provenance_claim": "author-developed controlled synthetic Roman Urdu-English commands with limited AI drafting assistance and final author review",
            "genuine_human_user_commands": 0,
        },
        "test_status": {
            "historical_consumed_subset": "75 split-specific colloquial commands from the 900-command locked-test partition",
            "historical_subset_reusable": False,
            "remaining_825_commands": "not used in the latest experiments but not authorized for post-hoc candidate selection",
            "new_locked_test_inference_authorized": False,
            "required_manuscript_wording": "Latest experiments did not read or predict the locked test; historically, one 75-command subset was consumed and must be disclosed.",
        },
        "candidate_decisions": {
            "primary_frozen_candidate": "Candidate V2 grounded char-SVM plus open-vocabulary parameter extraction and deterministic policy",
            "conservative_variant": "Candidate V3 evidence-gated policy; not promoted because coverage decreased and paired safety superiority was not established",
            "full_4200_char_svm": "post-hoc accuracy baseline; not promoted because unsafe executions increased from 11 to 20",
            "fine_tuned_mbert": "post-hoc neural baseline; inferior to training-matched char-SVM on full-operation exactness and unsafe execution",
            "location_confidence_gate": "post-hoc risk-coverage diagnostic; no threshold promoted",
        },
        "central_new_findings": {
            "training_matched_full_exact": {"char_svm": 0.9566666666666667, "mbert": 0.85},
            "family_holdout": {"same_family_colloquial": 1.0, "colloquial_family_absent": 0.11142857142857143,
                               "english_dominant_family_absent": 0.6657142857142857},
            "colloquial_unsafe_taxonomy": {"unsafe_executions": 65, "wrong_location_involved": 63},
            "augmentation_curve_full_exact": {"0_percent": 0.11142857142857143, "10_percent": 0.7514285714285714,
                                               "25_percent": 0.9371428571428572, "50_percent": 0.98, "100_percent": 1.0},
        },
        "manuscript_rules": [
            "Keep confirmatory, frozen diagnostic, and post-hoc exploratory evidence visibly separate.",
            "Never describe all 900 locked-test commands as evaluated by the historical final system.",
            "State that 75 is both a semantic-group count in each held-out partition and, separately, the size of one historical consumed command subset.",
            "Do not claim genuine human-user language, natural-user generalization, deployment safety, or independent verifier evidence.",
            "Do not select or promote a validation-derived confidence threshold.",
            "Report all-family results, including negative cascade and representation-sweep outcomes.",
            "Describe zero unsafe events as zero observed events with finite-sample uncertainty.",
        ],
        "core_artifact_hashes": {
            name: {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": digest(path)}
            for name, path in CORE_ARTIFACTS.items()
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    freeze_path = OUTPUT / "freeze.json"
    freeze_path.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    audit_out = {
        "passed": len(freeze["core_artifact_hashes"]) == len(CORE_ARTIFACTS)
        and all(digest(ROOT / meta["path"]) == meta["sha256"] for meta in freeze["core_artifact_hashes"].values()),
        "registered_experiments": freeze["registered_experiments"],
        "new_locked_test_inference_authorized": False,
        "freeze_sha256": digest(freeze_path),
        "runner_sha256": digest(Path(__file__)),
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit_out, indent=2))


if __name__ == "__main__":
    main()
