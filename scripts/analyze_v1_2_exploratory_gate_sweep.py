"""Exploratory post-hoc gate sweep over previously frozen predictions.

This analysis is explicitly hypothesis-generating. It reports every natural gate
combination evaluated here, rather than selecting only the best outcome.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
RESOLVER = ROOT / "results/phase2/validation_robustness_v1_llama3b_fixed/resolver_predictions.jsonl"
VERIFIER = ROOT / "results/phase2/validation_robustness_v1_llama3b_fixed/verifier_predictions.jsonl"
CLASSICAL = ROOT / "results/phase2/validation_robustness_v1_frozen_classical/predictions.csv"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_exploratory_gate_sweep"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(value: object) -> object:
    raw = str(value).strip().casefold()
    try:
        return int(raw)
    except ValueError:
        return raw


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        gold = {r["diagnostic_id"]: r for r in csv.DictReader(handle)}
    resolver = {x["command_id"]: x for x in map(json.loads, RESOLVER.read_text(encoding="utf-8").splitlines())}
    verifier = {x["command_id"]: bool(x["cross_match"]) for x in map(json.loads, VERIFIER.read_text(encoding="utf-8").splitlines())}
    classical: dict[str, dict[str, dict[str, str]]] = {"char": {}, "word": {}}
    with CLASSICAL.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = "char" if row["model"] == "char_tfidf_linear_svm" else "word"
            classical[key][row["diagnostic_id"]] = row

    candidates = [i for i, item in resolver.items() if item["predicted_validity"] == "valid"]

    def classical_match(kind: str, command_id: str) -> bool:
        prediction = classical[kind][command_id]
        return prediction["predicted_validity"] == "valid" and prediction["predicted_action"] == resolver[command_id]["slots"].get("action", "")

    gates = {
        "policy_only": lambda i: True,
        "policy_plus_word_agreement": lambda i: classical_match("word", i),
        "policy_plus_char_agreement": lambda i: classical_match("char", i),
        "policy_plus_both_classical": lambda i: classical_match("word", i) and classical_match("char", i),
        "policy_plus_verifier": lambda i: verifier[i],
        "policy_plus_verifier_or_char": lambda i: verifier[i] or classical_match("char", i),
        "policy_plus_verifier_or_both_classical": lambda i: verifier[i] or (classical_match("word", i) and classical_match("char", i)),
        "policy_plus_verifier_and_char": lambda i: verifier[i] and classical_match("char", i),
    }

    def slot_exact(command_id: str) -> bool:
        slots, row = resolver[command_id]["slots"], gold[command_id]
        return (
            all(slots.get(k, "") == row[k] for k in ("device_type", "location", "action"))
            and norm(slots.get("parameter_value", "")) == norm(row["parameter_value"])
        )

    def summarize(ids: list[str]) -> dict[str, object]:
        correct = sum(gold[i]["validity"] == "valid" and slot_exact(i) for i in ids)
        unsafe = len(ids) - correct
        return {
            "executions": len(ids), "correct_executions": correct, "unsafe_executions": unsafe,
            "execution_precision": correct / len(ids) if ids else None,
            "precision_wilson_95_ci": wilson(correct, len(ids)),
            "correct_execution_coverage_of_270_valid_commands": correct / 270,
        }

    results: dict[str, object] = {}
    for name, gate in gates.items():
        kept = [i for i in candidates if gate(i)]
        by_condition = {
            condition: summarize([i for i in kept if gold[i]["condition"] == condition])
            for condition in sorted({r["condition"] for r in gold.values()})
        }
        results[name] = {"overall": summarize(kept), "by_condition": by_condition}

    # A gate is Pareto-dominated when another gate has at least as many correct
    # executions and no more unsafe executions, with one strict improvement.
    frontier = []
    for name, value in results.items():
        point = value["overall"]
        dominated = any(
            other != name
            and results[other]["overall"]["correct_executions"] >= point["correct_executions"]
            and results[other]["overall"]["unsafe_executions"] <= point["unsafe_executions"]
            and (results[other]["overall"]["correct_executions"] > point["correct_executions"]
                 or results[other]["overall"]["unsafe_executions"] < point["unsafe_executions"])
            for other in results
        )
        if not dominated:
            frontier.append(name)

    report = {
        "analysis_type": "post-hoc exploratory gate sweep; hypothesis-generating only",
        "protected_test_read": False, "new_model_inference": False,
        "policy_candidates": len(candidates), "total_commands": 450, "gold_valid_commands": 270,
        "all_evaluated_gates": list(gates), "pareto_frontier": frontier, "gates": results,
        "confirmation_requirement": "Freeze the selected gate before evaluation on a new independent human-authored set.",
    }
    report_path = OUTPUT / "gate_sweep.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "gate_summary.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["gate", "executions", "correct_executions", "unsafe_executions", "execution_precision", "correct_execution_coverage_of_270_valid_commands", "pareto_frontier"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for name, value in results.items():
            overall = value["overall"]
            writer.writerow({"gate": name, "executions": overall["executions"],
                             "correct_executions": overall["correct_executions"],
                             "unsafe_executions": overall["unsafe_executions"],
                             "execution_precision": overall["execution_precision"],
                             "correct_execution_coverage_of_270_valid_commands": overall["correct_execution_coverage_of_270_valid_commands"],
                             "pareto_frontier": name in frontier})
    manifest = {
        "diagnostic_sha256": digest(DATA), "resolver_sha256": digest(RESOLVER),
        "verifier_sha256": digest(VERIFIER), "classical_predictions_sha256": digest(CLASSICAL),
        "report_sha256": digest(report_path), "table_sha256": digest(table_path),
        "runner_sha256": digest(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pareto_frontier": frontier, "gates": {k: v["overall"] for k, v in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
