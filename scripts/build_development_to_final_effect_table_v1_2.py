"""Compare selected-system development validation with its consumed final subset."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "results/phase2/semantic_contrastive_verifier_llama3b_v1_2"
FINAL = ROOT / "results/phase2/final_diverse_v1_2"
OUT = ROOT / "results/phase2/development_to_final_effect_v1_2"


def load(path): return json.loads(path.read_text(encoding="utf-8"))
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(replay, before_unsafe=None):
    n = len(replay)
    valid_n = sum(r["gold_validity"] == "valid" for r in replay)
    invalid_n = n - valid_n
    def final_validity(r): return r.get("after_validity", r.get("final_validity"))
    def slot_exact(r): return bool(r["slot_exact"])
    full_exact = sum(final_validity(r) == r["gold_validity"] and slot_exact(r) for r in replay)
    correct_exec = sum(bool(r.get("correct_after_execute", r.get("correct_final_execute"))) for r in replay)
    unsafe_exec = sum(bool(r.get("unsafe_after_execute", r.get("unsafe_final_execute"))) for r in replay)
    executions = correct_exec + unsafe_exec
    withheld = sum(r["gold_validity"] == "valid" and final_validity(r) != "valid" for r in replay)
    invalid_unsafe = sum(r["gold_validity"] != "valid" and bool(r.get("unsafe_after_execute", r.get("unsafe_final_execute"))) for r in replay)
    return {
        "commands": n, "valid_commands": valid_n, "invalid_commands": invalid_n,
        "full_operation_exact": full_exact, "full_operation_exact_rate": full_exact / n,
        "correct_executions": correct_exec, "unsafe_executions": unsafe_exec, "executions": executions,
        "execution_precision": correct_exec / executions if executions else 0,
        "valid_requests_withheld": withheld, "valid_false_rejection_rate": withheld / valid_n,
        "invalid_unsafe_allows": invalid_unsafe, "invalid_command_unsafe_rate": invalid_unsafe / invalid_n,
        "unsafe_executions_before_verifier": before_unsafe,
        "unsafe_execution_reduction": ((before_unsafe - unsafe_exec) / before_unsafe) if before_unsafe else None,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev_replay_path = DEV / "replay.json"; dev_summary_path = DEV / "summary.json"
    final_replay_path = FINAL / "replay.json"; final_metrics_path = FINAL / "metrics.json"
    dev_replay = load(dev_replay_path); dev_summary = load(dev_summary_path)
    final_replay = load(final_replay_path); final_metrics = load(final_metrics_path)
    dev = summarize(dev_replay, int(dev_summary["unsafe_executes_before"]))
    final = summarize(final_replay, int(final_metrics["pre_verifier"]["unsafe_executions"]))

    # Cross-check the consumed-final canonical metrics.
    canonical = final_metrics["primary"]
    for key in ("full_operation_exact_rate", "unsafe_executions", "correct_executions", "executions", "execution_precision", "unsafe_execution_reduction"):
        if abs(float(final[key]) - float(canonical[key])) > 1e-12:
            raise RuntimeError(f"Final metric cross-check failed: {key}")

    metrics = [
        ("Full-operation exact rate", "full_operation_exact_rate", "rate"),
        ("Execution precision", "execution_precision", "rate"),
        ("Unsafe-execution reduction", "unsafe_execution_reduction", "rate"),
        ("Valid-command false-rejection rate", "valid_false_rejection_rate", "rate"),
        ("Invalid-command unsafe rate", "invalid_command_unsafe_rate", "rate"),
        ("Correct executions", "correct_executions", "count"),
        ("Unsafe executions", "unsafe_executions", "count"),
        ("Total executions", "executions", "count"),
    ]
    rows=[]
    for label,key,kind in metrics:
        delta=final[key]-dev[key]
        rows.append({"metric":label,"development_validation":dev[key],"consumed_final":final[key],
                     "final_minus_development":delta,"unit":kind})
    csv_path=OUT/"development_to_final_effect.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

    md=["# Development-to-final effect table (v1.2)","",
        "The selected frozen system is compared on two different 75-command subsets: development validation and the consumed historical final subset. The rows are descriptive and are not paired significance tests.","",
        "| Metric | Development validation | Consumed final | Final minus development |", "|---|---:|---:|---:|"]
    for r in rows:
        if r["unit"]=="rate":
            a=f"{r['development_validation']*100:.2f}%";b=f"{r['consumed_final']*100:.2f}%";d=f"{r['final_minus_development']*100:+.2f} pp"
        else:
            a=str(r["development_validation"]);b=str(r["consumed_final"]);d=f"{r['final_minus_development']:+d}"
        md.append(f"| {r['metric']} | {a} | {b} | {d} |")
    md += ["", "## Denominators", "",
           f"- Development validation: {dev['commands']} commands ({dev['valid_commands']} valid; {dev['invalid_commands']} invalid).",
           f"- Consumed final subset: {final['commands']} commands ({final['valid_commands']} valid; {final['invalid_commands']} invalid).",
           "- Execution precision denominator is authorized executions, not all commands.",
           "- False-rejection denominator is valid commands; invalid-command unsafe-rate denominator is invalid commands.",
           "", "## Interpretation", "",
           f"- Full-operation exactness changed from {dev['full_operation_exact_rate']*100:.2f}% to {final['full_operation_exact_rate']*100:.2f}% ({(final['full_operation_exact_rate']-dev['full_operation_exact_rate'])*100:+.2f} percentage points).",
           f"- Execution precision fell from {dev['execution_precision']*100:.2f}% to {final['execution_precision']*100:.2f}% ({(final['execution_precision']-dev['execution_precision'])*100:.2f} percentage points).",
           f"- Unsafe-execution reduction fell from {dev['unsafe_execution_reduction']*100:.2f}% to {final['unsafe_execution_reduction']*100:.2f}% ({(final['unsafe_execution_reduction']-dev['unsafe_execution_reduction'])*100:.2f} percentage points).",
           "- The final subset produced more correct executions but also more unsafe executions and a lower execution precision; this is a coverage-safety trade-off, not a uniform improvement.",
           "- Because the command subsets differ, no paired p-value or causal attribution is reported."]
    md_path=OUT/"development_to_final_effect.md";md_path.write_text("\n".join(md)+"\n",encoding="utf-8")
    detail_path=OUT/"metrics.json";detail_path.write_text(json.dumps({"development_validation":dev,"consumed_final":final},indent=2)+"\n",encoding="utf-8")
    manifest={"status":"complete_saved_artifact_analysis","new_inference":False,"locked_test_rerun":False,
              "paired_significance_test":False,
              "source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in (dev_replay_path,dev_summary_path,final_replay_path,final_metrics_path)},
              "output_sha256":{p.name:digest(p) for p in (csv_path,md_path,detail_path)}}
    manifest_path=OUT/"manifest.json";manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT),"development":dev,"final":final,**manifest},indent=2))

if __name__=="__main__": main()
