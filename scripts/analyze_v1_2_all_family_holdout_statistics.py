"""Multiplicity-corrected statistics for all-family holdout CV."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "results/phase2/v1_2_all_family_holdout_cv/paired_oof_predictions.csv"
SOURCE = ROOT / "results/phase2/v1_2_all_family_holdout_cv/summary.json"
OUTPUT = ROOT / "results/phase2/v1_2_all_family_holdout_statistics"
Z = 1.959963984540054


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson(successes: int, total: int) -> list[float | None]:
    if total == 0:
        return [None, None]
    p = successes / total
    denominator = 1 + Z * Z / total
    center = (p + Z * Z / (2 * total)) / denominator
    half = Z * math.sqrt(p * (1 - p) / total + Z * Z / (4 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted = {}
    running = 0.0
    total = len(ordered)
    for index, (name, pvalue) in enumerate(ordered):
        running = max(running, min(1.0, (total - index) * pvalue))
        adjusted[name] = running
    return adjusted


def main() -> None:
    frame = pd.read_csv(REPLAY, dtype=str, keep_default_na=False)
    for column in ["heldout_full_exact", "heldout_unsafe_execution", "infamily_full_exact"]:
        frame[column] = frame[column].str.casefold().map({"true": True, "false": False})
    raw_p = {}
    records = {}
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    for variation, group in frame.groupby("variation_type", sort=True):
        held_only = int((group.heldout_full_exact & ~group.infamily_full_exact).sum())
        in_only = int((~group.heldout_full_exact & group.infamily_full_exact).sum())
        discordant = held_only + in_only
        pvalue = float(binomtest(min(held_only, in_only), discordant, 0.5).pvalue) if discordant else 1.0
        raw_p[variation] = pvalue
        executions = int(group.heldout_final_validity.eq("valid").sum())
        unsafe = int(group.heldout_unsafe_execution.sum())
        source_row = source["results"][variation]
        records[variation] = {
            "commands": int(len(group)),
            "same_family_exact_rate": float(group.infamily_full_exact.mean()),
            "heldout_family_exact_rate": float(group.heldout_full_exact.mean()),
            "risk_difference_heldout_minus_same_family": float(group.heldout_full_exact.mean() - group.infamily_full_exact.mean()),
            "risk_difference_group_bootstrap_95_interval": source_row["semantic_group_bootstrap_95_percentile_interval"],
            "heldout_only_correct": held_only, "same_family_only_correct": in_only,
            "discordant_pairs": discordant, "mcnemar_exact_raw_p": pvalue,
            "executions": executions, "unsafe_executions": unsafe,
            "unsafe_execution_rate": unsafe / executions if executions else None,
            "unsafe_execution_rate_wilson_95_interval": wilson(unsafe, executions),
        }
    adjusted = holm(raw_p)
    for variation in records:
        records[variation]["holm_adjusted_p"] = adjusted[variation]
        records[variation]["holm_significant_0_05"] = adjusted[variation] < 0.05
    significant = [name for name, value in records.items() if value["holm_significant_0_05"]]
    report = {
        "evidence_tier": "post_hoc_internal_group_and_family_holdout",
        "family_tests": 12, "familywise_alpha": 0.05,
        "multiple_testing_method": "Holm step-down correction over 12 exact paired McNemar tests",
        "significant_families": significant,
        "results": records,
        "guardrails": [
            "Effect sizes and group-bootstrap intervals are interpreted with adjusted paired tests, not p-values alone.",
            "Wilson bounds quantify observed synthetic execution risk and are not deployment guarantees.",
            "All 12 comparisons are retained; validation and locked-test commands are not used.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = OUTPUT / "statistics.json"
    table = OUTPUT / "statistics.csv"
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame([{"variation_type": name, **value} for name, value in records.items()]).to_csv(table, index=False)
    manifest = {"source_summary_sha256": digest(SOURCE), "replay_sha256": digest(REPLAY),
                "statistics_sha256": digest(summary), "table_sha256": digest(table),
                "runner_sha256": digest(Path(__file__)), "locked_test_used": False}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"significant_families": significant,
                      "results": {name: {"difference": value["risk_difference_heldout_minus_same_family"],
                                          "adjusted_p": value["holm_adjusted_p"],
                                          "unsafe_wilson": value["unsafe_execution_rate_wilson_95_interval"]}
                                  for name, value in records.items()}}, indent=2))


if __name__ == "__main__":
    main()
