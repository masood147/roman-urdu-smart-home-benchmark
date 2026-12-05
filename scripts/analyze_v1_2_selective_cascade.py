"""Exploratory replay of a character-SVM-to-grounded-LLM selective cascade."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
MODEL_DIR = ROOT / "results/phase2/validation_robustness_v1_char_svm_training_ablation"
PIPELINE_DIR = ROOT / "results/phase2/validation_robustness_v1_llama3b_fixed"
EFFICIENCY = ROOT / "results/phase2/validation_robustness_v1_efficiency/efficiency.json"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_selective_cascade"
THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def margin(scores) -> float:
    ordered = sorted((float(x) for x in scores), reverse=True)
    return ordered[0] - ordered[1]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    texts = [r["command_text"] for r in rows]
    action_model = joblib.load(MODEL_DIR / "standard_11_variants_action.joblib")
    validity_model = joblib.load(MODEL_DIR / "standard_11_variants_validity.joblib")
    actions = list(action_model.predict(texts)); validities = list(validity_model.predict(texts))
    action_scores = action_model.decision_function(texts); validity_scores = validity_model.decision_function(texts)
    margins = [min(margin(a), margin(v)) for a, v in zip(action_scores, validity_scores, strict=True)]
    replay = {r["diagnostic_id"]: r for r in json.loads((PIPELINE_DIR / "replay.json").read_text(encoding="utf-8"))}
    resolver = {r["command_id"]: r for r in map(json.loads, (PIPELINE_DIR / "resolver_predictions.jsonl").read_text(encoding="utf-8").splitlines())}
    verifier = {r["command_id"]: r for r in map(json.loads, (PIPELINE_DIR / "verifier_predictions.jsonl").read_text(encoding="utf-8").splitlines())}
    efficiency = json.loads(EFFICIENCY.read_text(encoding="utf-8"))
    svm_ms = efficiency["classical_models"]["char_tfidf_linear_svm"]["amortized_per_command_latency"]["mean_ms"]
    pipeline_latency = {
        command_id: float(item["latency_ms"]) + float(verifier.get(command_id, {}).get("latency_ms", 0))
        for command_id, item in resolver.items()
    }

    results = []
    route_rows = []
    for threshold in THRESHOLDS:
        correct = unsafe = svm_exec = llm_exec = 0
        escalated = 0; total_latency = svm_ms * len(rows)
        for index, row in enumerate(rows):
            command_id = row["diagnostic_id"]
            accept_svm = validities[index] == "valid" and margins[index] >= threshold
            if accept_svm:
                svm_exec += 1
                is_correct = row["validity"] == "valid" and actions[index] == row["action"]
                correct += int(is_correct); unsafe += int(not is_correct)
                route = "svm_execute"
            else:
                escalated += 1; total_latency += pipeline_latency[command_id]
                decision = replay[command_id]
                if decision["final_validity"] == "valid":
                    llm_exec += 1; correct += int(decision["correct_execute"]); unsafe += int(decision["unsafe_execute"])
                    route = "llm_execute"
                else:
                    route = "llm_abstain"
            route_rows.append({"threshold": threshold, "diagnostic_id": command_id, "route": route,
                               "svm_margin": margins[index]})
        executions = svm_exec + llm_exec
        results.append({
            "threshold": threshold, "svm_direct_executions": svm_exec,
            "llm_escalations": escalated, "llm_escalation_rate": escalated / 450,
            "llm_executions_after_escalation": llm_exec,
            "total_executions": executions, "correct_executions": correct, "unsafe_executions": unsafe,
            "execution_precision": correct / executions if executions else None,
            "correct_execution_coverage_of_270_valid_commands": correct / 270,
            "estimated_mean_latency_ms": total_latency / 450,
            "latency_reduction_vs_full_pipeline": 1 - (total_latency / 450) / efficiency["grounded_llama3b_pipeline"]["end_to_end_amortized_per_command"]["mean_ms"],
        })
    frontier = []
    for point in results:
        dominated = any(
            other["correct_executions"] >= point["correct_executions"]
            and other["unsafe_executions"] <= point["unsafe_executions"]
            and other["estimated_mean_latency_ms"] <= point["estimated_mean_latency_ms"]
            and (other["correct_executions"] > point["correct_executions"]
                 or other["unsafe_executions"] < point["unsafe_executions"]
                 or other["estimated_mean_latency_ms"] < point["estimated_mean_latency_ms"])
            for other in results
        )
        if not dominated:
            frontier.append(point["threshold"])
    report = {
        "analysis_type": "post-hoc exploratory selective cascade replay",
        "protected_test_read": False, "new_model_inference": False,
        "routing_rule": "Execute character-SVM predictions only when validity=valid and joint margin >= threshold; otherwise run the full grounded Llama pipeline.",
        "latency_warning": "SVM batch-amortized and observed sequential LLM latencies are combined estimates, not a live serving benchmark.",
        "thresholds": THRESHOLDS, "pareto_frontier_thresholds": frontier, "results": results,
        "confirmation_requirement": "Freeze one threshold and routing rule before evaluation on an independent set.",
    }
    report_path = OUTPUT / "cascade.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "cascade_summary.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]) + ["pareto_frontier"]); writer.writeheader()
        for row in results:
            writer.writerow({**row, "pareto_frontier": row["threshold"] in frontier})
    routes_path = OUTPUT / "routes.csv"
    with routes_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(route_rows[0])); writer.writeheader(); writer.writerows(route_rows)
    manifest = {"diagnostic_sha256": digest(DATA), "efficiency_sha256": digest(EFFICIENCY),
                "replay_sha256": digest(PIPELINE_DIR / "replay.json"),
                "report_sha256": digest(report_path), "table_sha256": digest(table_path),
                "routes_sha256": digest(routes_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
