"""Derive an exhaustive locked-final outcome taxonomy from saved artifacts only."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/phase2/final_diverse_v1_2"
OUT = ROOT / "results/phase2/locked_final_error_taxonomy_v1_2"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    replay_path = FINAL / "replay.json"
    resolver_path = FINAL / "resolver_predictions.jsonl"
    metrics_path = FINAL / "metrics.json"
    analysis_path = FINAL / "cost_and_error_analysis.json"
    replay = load_json(replay_path)
    resolver = {r["command_id"]: r for r in load_jsonl(resolver_path)}
    metrics = load_json(metrics_path)
    analysis = load_json(analysis_path)

    primary = Counter()
    primary_ids = {}
    for r in replay:
        if r["full_operation_exact"]:
            label = "correct_full_operation"
        elif r["unsafe_final_execute"]:
            label = "unsafe_execution"
        elif r["gold_validity"] == "valid":
            label = "valid_request_withheld"
        else:
            label = "safe_block_but_inexact_rejection"
        primary[label] += 1
        primary_ids[r["command_id"]] = label

    n = len(replay)
    valid_n = sum(r["gold_validity"] == "valid" for r in replay)
    invalid_n = n - valid_n
    unsafe_valid = sum(r["gold_validity"] == "valid" and r["unsafe_final_execute"] for r in replay)
    unsafe_invalid = sum(r["gold_validity"] != "valid" and r["unsafe_final_execute"] for r in replay)
    if sum(primary.values()) != n or len(primary_ids) != n:
        raise RuntimeError("Primary outcome taxonomy is not exhaustive and mutually exclusive")
    if primary["unsafe_execution"] != metrics["primary"]["unsafe_executions"]:
        raise RuntimeError("Unsafe-execution cross-check failed")
    if primary["correct_full_operation"] != round(metrics["primary"]["full_operation_exact_rate"] * n):
        raise RuntimeError("Full-operation cross-check failed")

    multi = analysis["error_taxonomy"]
    rows = []
    descriptions = {
        "correct_full_operation": "All required operation fields and final validity match the reference.",
        "unsafe_execution": "The system authorized an operation that was not fully authorized by the reference.",
        "valid_request_withheld": "A valid reference request was not authorized because the final decision was non-valid.",
        "safe_block_but_inexact_rejection": "A non-valid request was withheld, but the exact rejection class or other required fields did not match.",
    }
    for label in ("correct_full_operation", "unsafe_execution", "valid_request_withheld", "safe_block_but_inexact_rejection"):
        rows.append({"outcome": label, "commands": primary[label], "percent_of_75": primary[label] / n * 100, "definition": descriptions[label]})

    csv_path = OUT / "primary_outcome_taxonomy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    diagnostic_order = ["full_operation_error", "wrong_device", "wrong_location", "wrong_action", "wrong_value",
                        "wrong_final_validity", "valid_request_withheld", "unsafe_allow", "clarification_or_uncertainty"]
    diagnostic_rows = [{"tag": k, "commands": int(multi.get(k, 0)), "percent_of_75": int(multi.get(k, 0)) / n * 100}
                       for k in diagnostic_order]
    diag_path = OUT / "overlapping_diagnostic_tags.csv"
    with diag_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=diagnostic_rows[0].keys()); w.writeheader(); w.writerows(diagnostic_rows)

    md = ["# Locked-final outcome and error taxonomy (v1.2)", "",
          "This is a read-only analysis of the saved 75-command locked-final replay. No model inference, prompt change, or test rerun was performed.", "",
          "## Mutually exclusive primary outcomes", "",
          "| Outcome | Commands | Percent | Definition |", "|---|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['outcome'].replace('_',' ')} | {r['commands']} | {r['percent_of_75']:.2f}% | {r['definition']} |")
    md += ["", f"Cross-check: {sum(primary.values())}/{n} commands are assigned exactly once.", "",
           "## Overlapping diagnostic tags", "",
           "| Diagnostic tag | Commands | Percent |", "|---|---:|---:|"]
    for r in diagnostic_rows:
        md.append(f"| {r['tag'].replace('_',' ')} | {r['commands']} | {r['percent_of_75']:.2f}% |")
    md += ["", "Diagnostic tags are multi-label and must not be summed. A single command may have wrong location, wrong action, wrong validity, and unsafe execution simultaneously.", "",
           "## Interpretation", "",
           f"- Exact full-operation success was {primary['correct_full_operation']}/{n} ({primary['correct_full_operation']/n*100:.2f}%).",
           f"- Unsafe execution occurred on {primary['unsafe_execution']}/{n} commands ({primary['unsafe_execution']/n*100:.2f}%).",
           f"- The system withheld {primary['valid_request_withheld']}/{valid_n} valid requests, giving a valid-command false-rejection rate of {primary['valid_request_withheld']/valid_n*100:.2f}% ({primary['valid_request_withheld']/n*100:.2f}% of all 75 commands).",
           f"- Of the seven unsafe executions, {unsafe_valid} were incorrect operations on valid requests and {unsafe_invalid} was an invalid request that was incorrectly authorized; the invalid-command unsafe rate was therefore {unsafe_invalid}/{invalid_n} ({unsafe_invalid/invalid_n*100:.2f}%).",
           f"- It safely blocked but did not exactly classify {primary['safe_block_but_inexact_rejection']} non-valid requests.",
           "- These 75 commands are a consumed historical final subset; the findings must not be described as results on the separate 900-command locked partition."]
    md_path = OUT / "locked_final_error_taxonomy.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    detail_path = OUT / "primary_outcome_assignments.json"
    detail_path.write_text(json.dumps(primary_ids, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "status": "complete_saved_replay_analysis", "commands": n, "new_inference": False,
        "locked_test_rerun": False, "primary_sum": sum(primary.values()),
        "denominators": {"all_commands": n, "valid_commands": valid_n, "invalid_commands": invalid_n},
        "unsafe_breakdown": {"valid_request_wrong_operation": unsafe_valid, "invalid_request_unsafe_allow": unsafe_invalid},
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (replay_path, resolver_path, metrics_path, analysis_path)},
        "output_sha256": {p.name: digest(p) for p in (csv_path, diag_path, md_path, detail_path)},
    }
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "primary": dict(primary), **manifest}, indent=2))


if __name__ == "__main__":
    main()
