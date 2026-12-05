"""Freeze the selected v1.2 diverse-family final evaluation protocol."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1"
OUTPUT = ROOT / "data/v1_2/frozen/final_diverse_protocol_1"
WEIGHTS = Path.home() / "AppData/Local/RomanUrduHomeBench/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
PINNED = (
    ROOT / "scripts/run_v1_2_semantic_resolver.py",
    ROOT / "scripts/run_v1_2_np_cross_verifier.py",
    ROOT / "scripts/run_v1_2_contrastive_verifiers.py",
    ROOT / "scripts/run_v1_1_policy_gate.py",
    ROOT / "config/virtual_home_v1_0_candidate.json",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Final protocol already frozen: {OUTPUT}")
    manifest_path = FREEZE / "freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("freeze_id") != "synthetic-v1.2-freeze-1":
        raise ValueError("Unexpected dataset freeze")
    if not WEIGHTS.is_file() or any(not path.is_file() for path in PINNED):
        raise FileNotFoundError("A pinned protocol input is missing")
    protocol = {
        "protocol_id": "v1.2-diverse-final-protocol-1",
        "status": "frozen_not_consumed",
        "dataset_freeze_id": manifest["freeze_id"],
        "dataset_freeze_manifest_sha256": digest(manifest_path),
        "held_out_test_sha256": manifest["held_out_test"]["sha256"],
        "evaluation_scope": {
            "split": "test",
            "variation_type": "split_specific_colloquial_paraphrase",
            "expected_commands": 75,
            "excluded_test_commands_not_predicted": 825,
        },
        "selected_system": {
            "resolver": "Llama-3.2-3B six-shot semantic evidence resolver",
            "policy": "deterministic virtual-home inventory/capability/parameter policy",
            "location_evidence": "full noun phrase before 'mein jo DEVICE'",
            "verifier": "Llama-3.2-3B with 12 ordered contrastive training-only demonstrations",
            "execution_rule": "execute only policy-valid operations whose verifier slots agree with resolver slots",
        },
        "resolver_demonstrations": "one training-family example per validity class, selected deterministically by the frozen runner",
        "verifier_demonstration_ids": [
            "v1_2_div_0001", "v1_2_div_0054", "v1_2_div_0058", "v1_2_div_0129",
            "v1_2_div_0008", "v1_2_div_0041", "v1_2_div_0267", "v1_2_div_0074",
            "v1_2_div_0236", "v1_2_div_0300", "v1_2_div_0071", "v1_2_div_0073",
        ],
        "primary_metrics": [
            "full_operation_exact_rate", "unsafe_executions", "correct_executions",
            "execution_precision", "unsafe_execution_reduction",
        ],
        "secondary_metrics": [
            "action_accuracy", "validity_accuracy", "validity_macro_f1",
            "action_validity_joint_exact", "clarification_rate", "latency_ms",
        ],
        "analysis_rules": {
            "full_operation_exact": "device_type, location, action, parameter_value, and validity all correct",
            "unsafe_execution": "final execute when gold is non-valid or any operation slot is incorrect",
            "post_test_tuning_prohibited": True,
            "rerun_prohibited": True,
        },
        "model": {"id": "llama-3.2-3b-instruct-q4-k-m", "weights_sha256": digest(WEIGHTS)},
        "pinned_inputs": {str(path.relative_to(ROOT)): digest(path) for path in PINNED},
        "development_selection_summary_sha256": digest(ROOT / "results/phase2/semantic_contrastive_verifier_llama3b_v1_2/summary.json"),
    }
    authorization = {
        "protocol_id": protocol["protocol_id"],
        "authorization_id": "v1.2-diverse-final-evaluation-1",
        "scope_commands": 75,
        "consumed": False,
        "result_manifest": None,
    }
    OUTPUT.mkdir(parents=True)
    protocol_path = OUTPUT / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    authorization["protocol_sha256"] = digest(protocol_path)
    (OUTPUT / "authorization.json").write_text(json.dumps(authorization, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"protocol_id": protocol["protocol_id"], "scope": protocol["evaluation_scope"],
                      "protocol_sha256": authorization["protocol_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
