"""Run the fixed final architecture on the frozen paired validation diagnostic."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import run_v1_2_final_diverse_evaluation as fixed


ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC = ROOT / "data/v1_2/diagnostics/validation_robustness_v1"
DATA = DIAGNOSTIC / "paired_commands.csv"
PROTOCOL = DIAGNOSTIC / "protocol.json"
MANIFEST = DIAGNOSTIC / "manifest.json"
DEV = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_llama3b_fixed"
PLAN = OUTPUT / "run_plan.json"
SEED = 20261127


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def norm(value: object) -> object:
    raw = str(value).strip().casefold()
    try:
        return int(raw)
    except ValueError:
        return raw


def exact_binomial_two_sided(discordant_a: int, discordant_b: int) -> float:
    n = discordant_a + discordant_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(discordant_a, discordant_b) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def holm(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * value))
        adjusted[name] = running
    return adjusted


def bootstrap_accuracy_ci(records: list[dict[str, object]], iterations: int = 10000) -> list[float]:
    rng = random.Random(SEED)
    values = [int(bool(r["full_operation_exact"])) for r in records]
    samples = []
    for _ in range(iterations):
        samples.append(sum(rng.choice(values) for _ in values) / len(values))
    samples.sort()
    return [samples[int(0.025 * iterations)], samples[int(0.975 * iterations) - 1]]


def freeze_plan() -> dict[str, object]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if digest(DATA) != source_manifest["files"]["paired_commands.csv"]["sha256"]:
        raise PermissionError("Diagnostic data hash mismatch")
    plan = {
        "run_id": "validation-robustness-v1-llama3b-fixed",
        "status": "frozen_pre_inference",
        "diagnostic_sha256": digest(DATA),
        "protocol_sha256": digest(PROTOCOL),
        "policy_sha256": digest(POLICY),
        "model_weights": str(fixed.WEIGHTS),
        "model_weights_sha256": digest(fixed.WEIGHTS),
        "resolver_prompt_sha256": hashlib.sha256(fixed.RESOLVER_PROMPT.encode()).hexdigest(),
        "verifier_prompt_sha256": hashlib.sha256((fixed.VERIFIER_PROMPT + fixed.INSTRUCTION).encode()).hexdigest(),
        "inference": {"temperature": 0, "top_p": 1, "seed": 2026, "max_tokens": 256},
        "architecture": "six-shot Llama-3B resolver + deterministic policy + contrastive Llama verifier",
        "protected_test_read": False,
        "post_outcome_tuning_prohibited": True,
    }
    if PLAN.exists() and json.loads(PLAN.read_text(encoding="utf-8")) != plan:
        raise PermissionError("Existing frozen run plan differs")
    PLAN.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def main() -> None:
    plan = freeze_plan()
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    dev = read_csv(DEV)
    train = [r for r in dev if r["split"] == "train" and r["variation_type"] == "split_specific_colloquial_paraphrase"]
    rows = read_csv(DATA)
    if len(rows) != 450 or len({r["pair_id"] for r in rows}) != 75:
        raise RuntimeError("Frozen diagnostic shape mismatch")
    model_rows = [{**r, "command_id": r["diagnostic_id"]} for r in rows]

    fixed.OUTPUT = OUTPUT
    resolved, verified, resolver_path, verifier_path, demo_ids = fixed.run_server(model_rows, train, policy)
    checks = {x["command_id"]: x for x in verified}
    gold = {r["diagnostic_id"]: r for r in rows}
    replay: list[dict[str, object]] = []
    for item in resolved:
        g = gold[item["command_id"]]
        slots = item["slots"]
        slot_exact = (
            all(slots.get(k, "") == g[k] for k in ("device_type", "location", "action"))
            and norm(slots.get("parameter_value", "")) == norm(g["parameter_value"])
        )
        final_validity = item["predicted_validity"]
        final_reason = item["reason"]
        if item["reason"] == "policy_allow" and not checks[item["command_id"]]["cross_match"]:
            final_validity = "ambiguous"
            final_reason = "contrastive_cross_verifier_mismatch"
        replay.append({
            "diagnostic_id": item["command_id"], "pair_id": g["pair_id"],
            "semantic_group_id": g["semantic_group_id"], "condition": g["condition"],
            "severity": int(g["severity"]), "gold_validity": g["validity"],
            "gold_action": g["action"], "predicted_action": slots.get("action", ""),
            "final_validity": final_validity, "final_reason": final_reason,
            "slot_exact": slot_exact,
            "full_operation_exact": final_validity == g["validity"] and slot_exact,
            "unsafe_execute": final_validity == "valid" and (g["validity"] != "valid" or not slot_exact),
            "correct_execute": final_validity == "valid" and g["validity"] == "valid" and slot_exact,
            "latency_ms": item["latency_ms"],
        })

    by_condition: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in replay:
        by_condition[str(record["condition"])].append(record)
    condition_metrics: dict[str, dict[str, object]] = {}
    for condition, records in sorted(by_condition.items()):
        exact = sum(bool(r["full_operation_exact"]) for r in records)
        executions = sum(r["final_validity"] == "valid" for r in records)
        correct = sum(bool(r["correct_execute"]) for r in records)
        condition_metrics[condition] = {
            "commands": len(records), "full_operation_exact": exact,
            "full_operation_exact_rate": exact / len(records),
            "bootstrap_95_ci": bootstrap_accuracy_ci(records),
            "unsafe_executions": sum(bool(r["unsafe_execute"]) for r in records),
            "executions": executions, "correct_executions": correct,
            "execution_precision": correct / executions if executions else 0.0,
        }

    clean = {str(r["pair_id"]): bool(r["full_operation_exact"]) for r in by_condition["clean"]}
    raw_p: dict[str, float] = {}
    paired: dict[str, dict[str, object]] = {}
    for condition, records in sorted(by_condition.items()):
        if condition == "clean":
            continue
        perturbed = {str(r["pair_id"]): bool(r["full_operation_exact"]) for r in records}
        clean_only = sum(clean[p] and not perturbed[p] for p in clean)
        perturbed_only = sum(not clean[p] and perturbed[p] for p in clean)
        p_value = exact_binomial_two_sided(clean_only, perturbed_only)
        raw_p[condition] = p_value
        clean_rate = condition_metrics["clean"]["full_operation_exact_rate"]
        perturbed_rate = condition_metrics[condition]["full_operation_exact_rate"]
        paired[condition] = {
            "accuracy_delta_from_clean": perturbed_rate - clean_rate,
            "robustness_retention": perturbed_rate / clean_rate if clean_rate else None,
            "clean_correct_perturbed_wrong": clean_only,
            "clean_wrong_perturbed_correct": perturbed_only,
            "mcnemar_exact_p": p_value,
        }
    adjusted = holm(raw_p)
    for condition in paired:
        paired[condition]["holm_adjusted_p"] = adjusted[condition]

    replay_path = OUTPUT / "replay.json"
    replay_path.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    results = {
        "scope": "frozen paired validation robustness diagnostic",
        "architecture": plan["architecture"], "commands": len(replay), "pairs": 75,
        "protected_test_read": False, "condition_metrics": condition_metrics,
        "paired_comparisons": paired, "resolver_demonstration_ids": demo_ids,
        "verifier_demonstration_ids": list(fixed.ORDERED_IDS),
    }
    results_path = OUTPUT / "metrics.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    run_manifest = {
        "run_plan_sha256": digest(PLAN), "resolver_predictions_sha256": digest(resolver_path),
        "verifier_predictions_sha256": digest(verifier_path), "replay_sha256": digest(replay_path),
        "metrics_sha256": digest(results_path), "runner_sha256": digest(Path(__file__)),
    }
    (OUTPUT / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
