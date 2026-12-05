"""Build canonical cost/call-budget tables from saved artifacts only."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase2" / "unified_cost_accounting_v1_2"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(condition, scope, commands, resolver, verifier, mean_ms, median_ms, mode, tier, source):
    calls = resolver + verifier
    return {
        "condition": condition,
        "scope": scope,
        "commands": commands,
        "resolver_calls": resolver,
        "verifier_calls": verifier,
        "total_llm_calls": calls,
        "llm_calls_per_command": calls / commands if commands else 0,
        "mean_latency_ms_per_command": mean_ms,
        "median_latency_ms_per_command": median_ms,
        "observed_compute_seconds_per_command": mean_ms / 1000,
        "measurement_mode": mode,
        "evidence_tier": tier,
        "source_artifact": source.as_posix(),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    final_path = ROOT / "results/phase2/final_diverse_v1_2/cost_and_error_analysis.json"
    eff_path = ROOT / "results/phase2/validation_robustness_v1_efficiency/efficiency.json"
    hybrid_path = ROOT / "results/phase2/validation_robustness_v1_grounded_hybrid_efficiency/efficiency.json"
    final = load(final_path)
    eff = load(eff_path)
    hybrid = load(hybrid_path)
    rows = []

    for c in final["cost_conditions"]:
        rows.append(row(
            c["condition"], c["scope"], c["commands"], c["resolver_calls"],
            c["verifier_calls"], c["mean_end_to_end_ms"], None,
            "sequential local LLM request(s), end-to-end", c["evidence_level"], final_path.relative_to(ROOT)
        ))

    gp = eff["grounded_llama3b_pipeline"]
    rows.append(row(
        "Grounded Llama-3B pipeline", "450-command validation diagnostic", gp["commands"],
        gp["commands"], gp["verifier_calls"], gp["end_to_end_amortized_per_command"]["mean_ms"],
        gp["end_to_end_amortized_per_command"]["median_ms"],
        "sequential local LLM request(s), end-to-end", "frozen validation diagnostic", eff_path.relative_to(ROOT)
    ))

    for name, label in (("word_tfidf_logreg", "Word TF-IDF logistic regression"),
                        ("char_tfidf_linear_svm", "Character TF-IDF linear SVM")):
        x = eff["classical_models"][name]["amortized_per_command_latency"]
        rows.append(row(
            label, "450-command validation diagnostic", 450, 0, 0, x["mean_ms"], x["median_ms"],
            "warm-cache batch-amortized CPU inference", "frozen validation diagnostic", eff_path.relative_to(ROOT)
        ))

    x = hybrid["single_command_end_to_end_latency"]
    rows.append(row(
        "Five-head character-SVM plus deterministic policy (V1)",
        "450-command validation diagnostic; repeated single-command benchmark", 450, 0, 0,
        x["mean_ms"], x["median_ms"], "warm-cache single-command CPU inference",
        "exploratory hardware-specific benchmark", hybrid_path.relative_to(ROOT)
    ))

    fields = list(rows[0])
    csv_path = OUT / "unified_cost_accounting.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    md = [
        "# Unified cost and call-budget accounting (v1.2)", "",
        "This table is generated exclusively from saved artifacts; no model inference or locked-test rerun was performed.", "",
        "| Condition | Scope | Commands | Resolver calls | Verifier calls | Calls/command | Mean ms/command | Measurement mode | Evidence |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        md.append("| {condition} | {scope} | {commands} | {resolver_calls} | {verifier_calls} | {llm_calls_per_command:.3f} | {mean_latency_ms_per_command:.3f} | {measurement_mode} | {evidence_tier} |".format(**r))
    md += ["", "## Interpretation guardrails", "",
           "- Classical batch-amortized timing, classical single-command timing, and sequential LLM request timing are different measurement modes and must remain separately labelled.",
           "- Recorded wall-clock latency is a hardware-specific compute proxy, not energy use or monetary API cost.",
           "- Extra verifier calls must be reported with accuracy, execution precision, unsafe execution, and withholding outcomes; they are not free improvements.",
           "- The 75-command locked-final system used 106 total LLM calls (1.413 calls/command): 75 resolver calls and 31 conditional verifier calls.",
           "- V1 efficiency measurements must not be attributed to Candidate V2 or V3 without a dedicated benchmark."]
    md_path = OUT / "unified_cost_accounting.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    manifest = {
        "status": "complete_saved_artifact_analysis",
        "new_inference": False,
        "locked_test_rerun": False,
        "rows": len(rows),
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (final_path, eff_path, hybrid_path)},
        "outputs_sha256": {csv_path.name: sha256(csv_path), md_path.name: sha256(md_path)},
    }
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), **manifest}, indent=2))


if __name__ == "__main__":
    main()
