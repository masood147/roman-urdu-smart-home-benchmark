from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
OUT = ROOT / "results/phase2/group_aware_validation_bootstrap_v1_2"
REPORT = ROOT / "research/group_aware_validation_uncertainty.md"
SEED = 20261126
N_BOOT = 20_000

CONDITIONS = {
    "No verifier": ROOT / "results/phase2/semantic_np_cross_verifier_v1_2/replay.json",
    "Base Llama": ROOT / "results/phase2/semantic_np_cross_verifier_v1_2/replay.json",
    "Qwen": ROOT / "results/phase2/semantic_np_cross_verifier_qwen3b_v1_2/replay.json",
    "Dual consensus": ROOT / "results/phase2/semantic_verifier_consensus_v1_2/replay.json",
    "Ontology consensus": ROOT / "results/phase2/semantic_ontology_consensus_v1_2/replay.json",
    "Contrastive Llama": ROOT / "results/phase2/semantic_contrastive_verifier_llama3b_v1_2/replay.json",
    "Contrastive Qwen": ROOT / "results/phase2/semantic_contrastive_verifier_qwen3b_v1_2/replay.json",
    "Contrastive consensus": ROOT / "results/phase2/semantic_contrastive_consensus_v1_2/replay.json",
}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def ci(values: list[float]) -> list[float]:
    return [percentile(values, 0.025), percentile(values, 0.975)]


def load_group_map() -> dict[str, str]:
    with DATA.open(encoding="utf-8-sig", newline="") as handle:
        return {row["command_id"]: row["semantic_group_id"] for row in csv.DictReader(handle)}


def load_condition(name: str, path: Path, groups: dict[str, str]) -> dict[str, dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for row in rows:
        group = groups[row["command_id"]]
        if group in result:
            raise ValueError(f"{name}: more than one validation command in semantic group {group}")
        if name == "No verifier":
            predicted = row.get("before_validity", row.get("before"))
        elif "consensus" in name.lower():
            predicted = row["dual"]
        else:
            predicted = row["after_validity"]
        executes = predicted == "valid"
        correct = executes and row["gold_validity"] == "valid" and bool(row["slot_exact"])
        unsafe = executes and not correct
        result[group] = {
            "command_id": row["command_id"],
            "correct": int(correct),
            "unsafe": int(unsafe),
        }
    return result


def metrics(rows: list[dict]) -> dict[str, float]:
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    unsafe = sum(r["unsafe"] for r in rows)
    executions = correct + unsafe
    return {
        "correct_executions": correct,
        "unsafe_executions": unsafe,
        "execution_coverage": executions / n,
        "correct_execution_rate": correct / n,
        "unsafe_execution_rate": unsafe / n,
        "execution_precision": correct / executions if executions else 1.0,
    }


def main() -> None:
    group_map = load_group_map()
    conditions = {name: load_condition(name, path, group_map) for name, path in CONDITIONS.items()}
    common = sorted(set.intersection(*(set(rows) for rows in conditions.values())))
    if len(common) != 75:
        raise ValueError(f"Expected 75 shared semantic groups, found {len(common)}")

    rng = random.Random(SEED)
    samples = [[common[rng.randrange(len(common))] for _ in common] for _ in range(N_BOOT)]
    output = {
        "scope": "saved v1.2 diverse validation outputs only; locked test not read",
        "semantic_groups": len(common),
        "commands": len(common),
        "bootstrap_replicates": N_BOOT,
        "seed": SEED,
        "conditions": {},
        "paired_deltas_vs_contrastive_llama": {},
    }

    for name, by_group in conditions.items():
        point = metrics([by_group[g] for g in common])
        boot = [metrics([by_group[g] for g in sample]) for sample in samples]
        output["conditions"][name] = {
            "point": point,
            "group_bootstrap_95_ci": {
                key: ci([b[key] for b in boot])
                for key in ("correct_execution_rate", "unsafe_execution_rate", "execution_coverage", "execution_precision")
            },
        }

    selected = conditions["Contrastive Llama"]
    for name, by_group in conditions.items():
        if name == "Contrastive Llama":
            continue
        deltas = {"correct_execution_rate": [], "unsafe_execution_rate": [], "execution_precision": []}
        for sample in samples:
            a = metrics([selected[g] for g in sample])
            b = metrics([by_group[g] for g in sample])
            for key in deltas:
                deltas[key].append(a[key] - b[key])
        output["paired_deltas_vs_contrastive_llama"][name] = {
            key: {
                "estimate": output["conditions"]["Contrastive Llama"]["point"][key]
                - output["conditions"][name]["point"][key],
                "group_bootstrap_95_ci": ci(values),
            }
            for key, values in deltas.items()
        }

    OUT.mkdir(parents=True, exist_ok=True)
    result_path = OUT / "group_bootstrap_results.json"
    csv_path = OUT / "condition_summary.csv"
    result_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "correct_exec", "unsafe_exec", "coverage", "precision", "correct_rate_ci", "unsafe_rate_ci", "precision_ci"])
        for name, result in output["conditions"].items():
            p, c = result["point"], result["group_bootstrap_95_ci"]
            writer.writerow([name, p["correct_executions"], p["unsafe_executions"], f'{p["execution_coverage"]:.4f}', f'{p["execution_precision"]:.4f}', json.dumps(c["correct_execution_rate"]), json.dumps(c["unsafe_execution_rate"]), json.dumps(c["execution_precision"])])

    selected_ci = output["conditions"]["Contrastive Llama"]["group_bootstrap_95_ci"]
    selected_point = output["conditions"]["Contrastive Llama"]["point"]
    base_delta = output["paired_deltas_vs_contrastive_llama"]["No verifier"]
    dual_delta = output["paired_deltas_vs_contrastive_llama"]["Dual consensus"]
    lines = [
        "# Group-aware validation uncertainty analysis",
        "",
        "## Scope and protocol",
        "",
        "This analysis uses only saved outputs for the 75-command split-specific v1.2 validation subset. Each command belongs to a different semantic group, and 20,000 bootstrap samples resample semantic groups with replacement. The consumed locked test is not read or rerun. Confidence intervals are percentile 95% intervals and describe validation uncertainty rather than population-wide performance.",
        "",
        "## Results",
        "",
        "| Condition | Correct executions | Unsafe executions | Coverage | Execution precision |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in output["conditions"].items():
        p = result["point"]
        lines.append(f'| {name} | {p["correct_executions"]} | {p["unsafe_executions"]} | {p["execution_coverage"]:.3f} | {p["execution_precision"]:.3f} |')
    lines += [
        "",
        "The selected contrastive Llama verifier produced "
        f'{selected_point["correct_executions"]} correct and {selected_point["unsafe_executions"]} unsafe executions. '
        f'Its execution precision was {selected_point["execution_precision"]:.3f} '
        f'(group-bootstrap 95% CI {selected_ci["execution_precision"][0]:.3f}-{selected_ci["execution_precision"][1]:.3f}).',
        "",
        "Relative to no verification, the selected condition changed the unsafe-execution rate by "
        f'{base_delta["unsafe_execution_rate"]["estimate"]:.3f} '
        f'(95% CI {base_delta["unsafe_execution_rate"]["group_bootstrap_95_ci"][0]:.3f} to {base_delta["unsafe_execution_rate"]["group_bootstrap_95_ci"][1]:.3f}) '
        "and the correct-execution rate by "
        f'{base_delta["correct_execution_rate"]["estimate"]:.3f} '
        f'(95% CI {base_delta["correct_execution_rate"]["group_bootstrap_95_ci"][0]:.3f} to {base_delta["correct_execution_rate"]["group_bootstrap_95_ci"][1]:.3f}).',
        "",
        "Against dual consensus, the selected condition changed the correct-execution rate by "
        f'{dual_delta["correct_execution_rate"]["estimate"]:.3f} '
        f'(95% CI {dual_delta["correct_execution_rate"]["group_bootstrap_95_ci"][0]:.3f} to {dual_delta["correct_execution_rate"]["group_bootstrap_95_ci"][1]:.3f}) '
        "and the unsafe-execution rate by "
        f'{dual_delta["unsafe_execution_rate"]["estimate"]:.3f} '
        f'(95% CI {dual_delta["unsafe_execution_rate"]["group_bootstrap_95_ci"][0]:.3f} to {dual_delta["unsafe_execution_rate"]["group_bootstrap_95_ci"][1]:.3f}).',
        "",
        "## Interpretation",
        "",
        "The bootstrap quantifies the instability expected from only 75 semantic groups. It supports a strong descriptive safety improvement over the no-verifier condition, but it does not turn the selected verifier into deployment evidence. Comparisons among already conservative verifier variants remain uncertain because their correct- and unsafe-execution counts differ by only a few groups.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    source_paths = sorted(set(CONDITIONS.values()) | {DATA})
    manifest = {
        "status": "complete_saved_output_group_bootstrap",
        "new_inference": False,
        "locked_test_read": False,
        "semantic_groups": len(common),
        "bootstrap_replicates": N_BOOT,
        "seed": SEED,
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in source_paths},
        "output_sha256": {
            result_path.name: digest(result_path),
            csv_path.name: digest(csv_path),
            str(REPORT.relative_to(ROOT)): digest(REPORT),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "report": str(REPORT), "groups": len(common), "replicates": N_BOOT}, indent=2))


if __name__ == "__main__":
    main()
