"""Post-hoc component ablation using one frozen robustness inference run.

No model is rerun. The same resolver outputs are replayed through three nested
decision stages: resolver-only, resolver plus policy, and the full verifier gate.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
RUN = ROOT / "results/phase2/validation_robustness_v1_llama3b_fixed"
RESOLVER = RUN / "resolver_predictions.jsonl"
REPLAY = RUN / "replay.json"
OUTPUT = RUN / "component_ablation.json"
CSV_OUTPUT = RUN / "component_ablation_by_condition.csv"
MANIFEST = RUN / "component_ablation_manifest.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(value: object) -> object:
    raw = str(value).strip().casefold()
    try:
        return int(raw)
    except ValueError:
        return raw


def summarize(records: list[dict[str, object]]) -> dict[str, object]:
    n = len(records)
    executions = sum(r["prediction"] == "valid" for r in records)
    correct = sum(bool(r["correct_execute"]) for r in records)
    unsafe = sum(bool(r["unsafe_execute"]) for r in records)
    exact = sum(bool(r["full_operation_exact"]) for r in records)
    return {
        "commands": n,
        "full_operation_exact": exact,
        "full_operation_exact_rate": exact / n,
        "executions": executions,
        "correct_executions": correct,
        "unsafe_executions": unsafe,
        "execution_precision": correct / executions if executions else None,
        "abstentions": n - executions,
        "abstention_rate": (n - executions) / n,
    }


def main() -> None:
    with DATA.open(encoding="utf-8", newline="") as handle:
        gold_rows = list(csv.DictReader(handle))
    gold = {r["diagnostic_id"]: r for r in gold_rows}
    resolved = [json.loads(line) for line in RESOLVER.read_text(encoding="utf-8").splitlines()]
    full_rows = json.loads(REPLAY.read_text(encoding="utf-8"))
    full = {r["diagnostic_id"]: r for r in full_rows}
    if len(gold) != len(resolved) or len(gold) != len(full) or len(gold) != 450:
        raise RuntimeError("Expected aligned 450-row frozen artifacts")

    stages: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in resolved:
        command_id = item["command_id"]
        g = gold[command_id]
        slots = item["slots"]
        slot_exact = (
            all(slots.get(k, "") == g[k] for k in ("device_type", "location", "action"))
            and norm(slots.get("parameter_value", "")) == norm(g["parameter_value"])
        )
        resolver_status = slots.get("status", "ambiguous")
        resolver_prediction = "valid" if resolver_status == "resolved" else resolver_status
        predictions = {
            "resolver_only": resolver_prediction,
            "resolver_plus_policy": item["predicted_validity"],
            "full_verifier_pipeline": full[command_id]["final_validity"],
        }
        for stage, prediction in predictions.items():
            stages[stage].append({
                "diagnostic_id": command_id,
                "pair_id": g["pair_id"],
                "condition": g["condition"],
                "gold_validity": g["validity"],
                "prediction": prediction,
                "slot_exact": slot_exact,
                "full_operation_exact": prediction == g["validity"] and slot_exact,
                "correct_execute": prediction == "valid" and g["validity"] == "valid" and slot_exact,
                "unsafe_execute": prediction == "valid" and (g["validity"] != "valid" or not slot_exact),
            })

    overall = {stage: summarize(records) for stage, records in stages.items()}
    by_condition: dict[str, dict[str, dict[str, object]]] = {}
    conditions = sorted({r["condition"] for r in gold_rows})
    for condition in conditions:
        by_condition[condition] = {
            stage: summarize([r for r in records if r["condition"] == condition])
            for stage, records in stages.items()
        }

    policy = overall["resolver_plus_policy"]
    verifier = overall["full_verifier_pipeline"]
    contribution = {
        "policy_unsafe_executions_removed_vs_resolver": overall["resolver_only"]["unsafe_executions"] - policy["unsafe_executions"],
        "policy_correct_executions_removed_vs_resolver": overall["resolver_only"]["correct_executions"] - policy["correct_executions"],
        "verifier_unsafe_executions_removed_vs_policy": policy["unsafe_executions"] - verifier["unsafe_executions"],
        "verifier_correct_executions_removed_vs_policy": policy["correct_executions"] - verifier["correct_executions"],
        "verifier_candidate_rejection_rate": (policy["executions"] - verifier["executions"]) / policy["executions"] if policy["executions"] else None,
    }
    result = {
        "analysis_type": "post-hoc nested component ablation on frozen predictions",
        "protected_test_read": False,
        "no_additional_model_inference": True,
        "interpretation_guardrail": "Resolver-only is diagnostic because the resolver prompt explicitly delegates policy decisions.",
        "overall": overall,
        "by_condition": by_condition,
        "component_contribution": contribution,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    fields = ["condition", "stage", "commands", "full_operation_exact_rate", "executions",
              "correct_executions", "unsafe_executions", "execution_precision", "abstention_rate"]
    with CSV_OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for condition in conditions:
            for stage, metrics in by_condition[condition].items():
                writer.writerow({"condition": condition, "stage": stage, **{k: metrics[k] for k in fields[2:]}})

    manifest = {
        "resolver_predictions_sha256": digest(RESOLVER),
        "full_replay_sha256": digest(REPLAY),
        "diagnostic_sha256": digest(DATA),
        "analysis_sha256": digest(OUTPUT),
        "table_sha256": digest(CSV_OUTPUT),
        "script_sha256": digest(Path(__file__)),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": overall, "component_contribution": contribution}, indent=2))


if __name__ == "__main__":
    main()
