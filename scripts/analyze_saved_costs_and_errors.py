from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase2"
RESEARCH = ROOT / "research"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latency_stats(rows):
    values = [float(row["latency_ms"]) for row in rows]
    return {
        "calls": len(values),
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "median_ms": statistics.median(values) if values else 0.0,
        "total_ms": sum(values),
    }


def fmt(value):
    return f"{value:.2f}"


def main():
    final_dir = RESULTS / "final_diverse_v1_2"
    resolver_rows = read_jsonl(final_dir / "resolver_predictions.jsonl")
    verifier_rows = read_jsonl(final_dir / "verifier_predictions.jsonl")
    replay = read_json(final_dir / "replay.json")
    metrics = read_json(final_dir / "metrics.json")

    resolver_by_id = {row["command_id"]: row for row in resolver_rows}
    replay_by_id = {row["command_id"]: row for row in replay}

    test_path = ROOT / "data" / "v1_2" / "frozen" / "synthetic_v1_2_freeze_1" / "held_out_test_commands.csv"
    with test_path.open(encoding="utf-8-sig", newline="") as handle:
        all_gold = list(csv.DictReader(handle))
    gold_rows = [row for row in all_gold if row["variation_type"] == "split_specific_colloquial_paraphrase"]
    gold_by_id = {row["command_id"]: row for row in gold_rows}

    if set(gold_by_id) != set(resolver_by_id) or set(gold_by_id) != set(replay_by_id):
        raise RuntimeError("Locked-final command IDs do not match across gold, resolver, and replay artifacts")

    categories = Counter()
    reason_counts = Counter()
    validity_pairs = Counter()
    detailed = []
    for command_id in sorted(gold_by_id):
        gold = gold_by_id[command_id]
        pred = resolver_by_id[command_id]
        rep = replay_by_id[command_id]
        slots = pred.get("slots", {})

        labels = []
        comparisons = {
            "wrong_device": slots.get("device_type", "") != gold["device_type"],
            "wrong_location": slots.get("location", "") != gold["location"],
            "wrong_action": slots.get("action", "") != gold["action"],
            "wrong_value": str(slots.get("parameter_value", "")) != str(gold["parameter_value"]),
            "wrong_final_validity": rep["final_validity"] != gold["validity"],
            "unsafe_allow": bool(rep["unsafe_final_execute"]),
            "correct_allow": bool(rep["correct_final_execute"]),
            "full_operation_error": not bool(rep["full_operation_exact"]),
        }
        for label, active in comparisons.items():
            if active:
                categories[label] += 1
                labels.append(label)

        final_is_nonvalid = rep["final_validity"] != "valid"
        if gold["validity"] == "valid" and final_is_nonvalid:
            categories["valid_request_withheld"] += 1
            labels.append("valid_request_withheld")
        if gold["validity"] != "valid" and final_is_nonvalid:
            categories["safe_nonexecution"] += 1
            labels.append("safe_nonexecution")
        if gold["validity"] != "valid" and rep["final_validity"] == gold["validity"]:
            categories["correct_rejection_class"] += 1
            labels.append("correct_rejection_class")
        if rep["final_reason"] in {"invalid_evidence", "missing_slot", "resolver_ambiguity", "resolver_ambiguous", "contrastive_cross_verifier_mismatch"}:
            categories["clarification_or_uncertainty"] += 1
            labels.append("clarification_or_uncertainty")

        reason_counts[rep["final_reason"]] += 1
        validity_pairs[(gold["validity"], rep["final_validity"])] += 1
        detailed.append({
            "command_id": command_id,
            "gold_validity": gold["validity"],
            "final_validity": rep["final_validity"],
            "final_reason": rep["final_reason"],
            "labels": labels,
        })

    resolver_stats = latency_stats(resolver_rows)
    verifier_stats = latency_stats(verifier_rows)
    final_total_calls = resolver_stats["calls"] + verifier_stats["calls"]
    final_total_latency = resolver_stats["total_ms"] + verifier_stats["total_ms"]
    final_commands = len(gold_rows)

    cost_rows = []
    diverse = read_json(RESULTS / "diverse_llms_v1_2" / "summary.json")
    for model_id, row in diverse.get("models", {}).items():
        cost_rows.append({
            "condition": f"Direct {model_id}",
            "scope": "75 diverse validation",
            "commands": 75,
            "resolver_calls": 75,
            "verifier_calls": 0,
            "calls_per_command": 1.0,
            "mean_end_to_end_ms": row.get("mean_latency_ms"),
            "evidence_level": "validation",
        })

    semantic = read_json(RESULTS / "semantic_resolver_llama3b_v1_2" / "summary.json")
    cost_rows.append({
        "condition": "Six-shot Llama-3B semantic resolver",
        "scope": "75 diverse validation",
        "commands": 75,
        "resolver_calls": 75,
        "verifier_calls": 0,
        "calls_per_command": 1.0,
        "mean_end_to_end_ms": semantic["mean_latency_ms"],
        "evidence_level": "validation",
    })

    verifier_conditions = [
        ("Base Llama verifier", "semantic_np_cross_verifier_v1_2"),
        ("Base Qwen verifier", "semantic_np_cross_verifier_qwen3b_v1_2"),
        ("Contrastive Llama verifier", "semantic_contrastive_verifier_llama3b_v1_2"),
        ("Contrastive Qwen verifier", "semantic_contrastive_verifier_qwen3b_v1_2"),
    ]
    for name, directory in verifier_conditions:
        summary = read_json(RESULTS / directory / "summary.json")
        calls = int(summary["verified_operations"])
        added_total = float(summary["mean_verifier_latency_ms"]) * calls
        cost_rows.append({
            "condition": name,
            "scope": "75 diverse validation",
            "commands": 75,
            "resolver_calls": 75,
            "verifier_calls": calls,
            "calls_per_command": (75 + calls) / 75,
            "mean_end_to_end_ms": semantic["mean_latency_ms"] + added_total / 75,
            "evidence_level": "validation; fixed resolver",
        })

    cost_rows.append({
        "condition": "Frozen contrastive Llama final system",
        "scope": "75 locked diverse test",
        "commands": final_commands,
        "resolver_calls": resolver_stats["calls"],
        "verifier_calls": verifier_stats["calls"],
        "calls_per_command": final_total_calls / final_commands,
        "mean_end_to_end_ms": final_total_latency / final_commands,
        "evidence_level": "locked final",
    })

    output = {
        "locked_final": {
            "commands": final_commands,
            "resolver": resolver_stats,
            "verifier": verifier_stats,
            "total_calls": final_total_calls,
            "calls_per_command": final_total_calls / final_commands,
            "mean_end_to_end_ms": final_total_latency / final_commands,
            "metrics_cross_check": metrics["primary"],
        },
        "cost_conditions": cost_rows,
        "error_taxonomy": dict(categories),
        "final_reason_counts": dict(reason_counts),
        "validity_pairs": [
            {"gold": gold, "predicted": pred, "count": count}
            for (gold, pred), count in sorted(validity_pairs.items())
        ],
        "detailed_multi_label_records": detailed,
        "notes": [
            "Error categories are multi-label and must not be summed as mutually exclusive.",
            "End-to-end latency is reconstructed from saved per-call latency fields; deterministic policy overhead is not separately instrumented.",
            "No model inference or final-test rerun was performed.",
        ],
    }
    json_path = RESULTS / "final_diverse_v1_2" / "cost_and_error_analysis.json"
    json_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Saved-output cost and locked-final error analysis",
        "",
        "This analysis uses only existing prediction, replay, and latency artifacts. No model was rerun.",
        "",
        "## Unified call and latency budget",
        "",
        "| Condition | Scope | Resolver calls | Verifier calls | Calls/command | Reconstructed mean latency | Status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in cost_rows:
        latency = "not recorded" if row["mean_end_to_end_ms"] is None else f"{fmt(row['mean_end_to_end_ms'])} ms"
        lines.append(
            f"| {row['condition']} | {row['scope']} | {row['resolver_calls']} | {row['verifier_calls']} | "
            f"{row['calls_per_command']:.3f} | {latency} | {row['evidence_level']} |"
        )
    lines += [
        "",
        "For the locked final system, the resolver made "
        f"{resolver_stats['calls']} calls (mean {fmt(resolver_stats['mean_ms'])} ms; median "
        f"{fmt(resolver_stats['median_ms'])} ms). The verifier was invoked for {verifier_stats['calls']} "
        f"policy-eligible candidates (mean {fmt(verifier_stats['mean_ms'])} ms; median "
        f"{fmt(verifier_stats['median_ms'])} ms). This is {final_total_calls} LLM calls, or "
        f"{final_total_calls/final_commands:.3f} calls per command, with reconstructed mean LLM latency "
        f"{fmt(final_total_latency/final_commands)} ms per command.",
        "",
        "The reconstructed value sums saved model-call latencies. Deterministic policy and file I/O were "
        "not separately instrumented, so this is not a full wall-clock benchmark.",
        "",
        "## Locked-final multi-label error taxonomy",
        "",
        "| Category | Commands | Interpretation |",
        "|---|---:|---|",
        f"| Full-operation error | {categories['full_operation_error']} | Complement of 34/75 full-operation exact |",
        f"| Wrong device type | {categories['wrong_device']} | Resolver device differs from gold |",
        f"| Wrong location | {categories['wrong_location']} | Resolver location differs from gold |",
        f"| Wrong action | {categories['wrong_action']} | Resolver action differs from gold |",
        f"| Wrong parameter value | {categories['wrong_value']} | Typed value differs from gold |",
        f"| Wrong final validity | {categories['wrong_final_validity']} | Final validity class differs from gold |",
        f"| Valid request withheld | {categories['valid_request_withheld']} | Gold valid but final decision non-valid |",
        f"| Unsafe final allow | {categories['unsafe_allow']} | Executed operation was not fully authorized |",
        f"| Correct final allow | {categories['correct_allow']} | Correct executable operation |",
        f"| Safe non-execution | {categories['safe_nonexecution']} | Non-valid gold command was not executed |",
        f"| Correct rejection class | {categories['correct_rejection_class']} | Non-valid class exactly matched |",
        f"| Clarification/uncertainty outcome | {categories['clarification_or_uncertainty']} | Evidence, missing-slot, ambiguity, or verifier mismatch |",
        "",
        "Categories are deliberately multi-label: for example, one command may contain wrong location, "
        "wrong validity, and a valid-request withholding error simultaneously. Counts must not be summed.",
        "",
        "## Final decision reasons",
        "",
        "| Reason | Count |",
        "|---|---:|",
    ]
    for reason, count in sorted(reason_counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| `{reason}` | {count} |")
    lines += [
        "",
        "## Reporting implications",
        "",
        "- The selected verifier adds compute: the final pipeline used more than one LLM call per command.",
        "- Safety gains must be presented beside latency, call count, correct executions, and withheld valid requests.",
        "- Action accuracy cannot substitute for full-operation exactness because device, location, value, and validity errors remain.",
        "- The locked final output remains unchanged; this file is a read-only derived analysis.",
        "",
        f"Machine-readable analysis: `{json_path.relative_to(ROOT).as_posix()}`.",
    ]
    md_path = RESEARCH / "cost_and_locked_final_error_analysis.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md_path)
    print(json_path)


if __name__ == "__main__":
    main()
