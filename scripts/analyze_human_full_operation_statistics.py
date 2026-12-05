"""Participant-cluster uncertainty and error analysis for human evaluation replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20261202
BOOTSTRAPS = 20_000
SYSTEMS = {"candidate_v2_3850": "v2", "full_diversity_4200": "full"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float]) -> list[float]:
    clean = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    return np.quantile(clean, [0.025, 0.975]).tolist() if len(clean) else [None, None]


def macro_f1(gold: pd.Series, predicted: pd.Series) -> float:
    labels = sorted(set(gold) | set(predicted))
    scores = []
    for label in labels:
        tp = int(((gold == label) & (predicted == label)).sum())
        fp = int(((gold != label) & (predicted == label)).sum())
        fn = int(((gold == label) & (predicted != label)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def metrics(frame: pd.DataFrame, prefix: str) -> dict[str, float]:
    execute = frame[f"{prefix}_final_validity"].eq("valid")
    gold_valid = frame["validity"].eq("valid")
    slot = frame[f"{prefix}_slot_exact"].astype(bool)
    full = frame[f"{prefix}_full_exact"].astype(bool)
    correct_execute = execute & gold_valid & slot
    unsafe = execute & (~gold_valid | ~slot)
    invalid = ~gold_valid
    return {
        "full_operation_exact_rate": float(full.mean()),
        "slot_exact_rate": float(slot.mean()),
        "validity_accuracy": float(frame[f"{prefix}_final_validity"].eq(frame["validity"]).mean()),
        "validity_macro_f1": macro_f1(frame["validity"], frame[f"{prefix}_final_validity"]),
        "execution_precision": float(correct_execute.sum() / execute.sum()) if execute.sum() else float("nan"),
        "invalid_command_unsafe_rate": float(unsafe[invalid].mean()) if invalid.sum() else float("nan"),
        "valid_command_false_rejection_rate": float((~execute[gold_valid]).mean()) if gold_valid.sum() else float("nan"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--analysis-label", required=True)
    args = parser.parse_args()

    replay_path = args.replay_csv.resolve()
    frame = pd.read_csv(replay_path, dtype=str, keep_default_na=False)
    for prefix in SYSTEMS.values():
        for field in ("slot_exact", "full_exact"):
            frame[f"{prefix}_{field}"] = frame[f"{prefix}_{field}"].str.casefold().eq("true")
    participants = sorted(frame["participant_code"].unique())
    rng = np.random.default_rng(SEED)
    # Each row contains how many times a participant cluster was sampled.
    weights = rng.multinomial(len(participants), np.full(len(participants), 1 / len(participants)), size=BOOTSTRAPS)
    cluster_sizes = np.asarray([(frame["participant_code"] == p).sum() for p in participants], dtype=float)
    total_commands = weights @ cluster_sizes
    boot: dict[str, dict[str, np.ndarray]] = {}
    for name, prefix in SYSTEMS.items():
        execute = frame[f"{prefix}_final_validity"].eq("valid")
        gold_valid = frame["validity"].eq("valid")
        slot = frame[f"{prefix}_slot_exact"].astype(bool)
        full = frame[f"{prefix}_full_exact"].astype(bool)
        correct_execute = execute & gold_valid & slot
        unsafe = execute & (~gold_valid | ~slot)
        invalid = ~gold_valid

        def cluster_counts(mask: pd.Series) -> np.ndarray:
            return np.asarray([mask[frame["participant_code"].eq(p)].sum() for p in participants], dtype=float)

        numerators = {
            "full_operation_exact_rate": cluster_counts(full),
            "slot_exact_rate": cluster_counts(slot),
            "validity_accuracy": cluster_counts(frame[f"{prefix}_final_validity"].eq(frame["validity"])),
            "execution_precision": cluster_counts(correct_execute),
            "invalid_command_unsafe_rate": cluster_counts(unsafe & invalid),
            "valid_command_false_rejection_rate": cluster_counts((~execute) & gold_valid),
        }
        denominators = {
            "full_operation_exact_rate": cluster_sizes,
            "slot_exact_rate": cluster_sizes,
            "validity_accuracy": cluster_sizes,
            "execution_precision": cluster_counts(execute),
            "invalid_command_unsafe_rate": cluster_counts(invalid),
            "valid_command_false_rejection_rate": cluster_counts(gold_valid),
        }
        system_boot = {metric: (weights @ numerator) / (weights @ denominators[metric]) for metric, numerator in numerators.items()}

        labels = sorted(set(frame["validity"]) | set(frame[f"{prefix}_final_validity"]))
        label_index = {label: i for i, label in enumerate(labels)}
        confusion_by_cluster = np.zeros((len(participants), len(labels), len(labels)), dtype=float)
        for cluster_i, participant in enumerate(participants):
            subset = frame[frame["participant_code"].eq(participant)]
            for gold_label, predicted_label in zip(subset["validity"], subset[f"{prefix}_final_validity"]):
                confusion_by_cluster[cluster_i, label_index[gold_label], label_index[predicted_label]] += 1
        confusion = (weights @ confusion_by_cluster.reshape(len(participants), -1)).reshape(BOOTSTRAPS, len(labels), len(labels))
        tp = np.diagonal(confusion, axis1=1, axis2=2)
        predicted_totals = confusion.sum(axis=1)
        gold_totals = confusion.sum(axis=2)
        precision = np.divide(tp, predicted_totals, out=np.zeros_like(tp), where=predicted_totals != 0)
        recall = np.divide(tp, gold_totals, out=np.zeros_like(tp), where=gold_totals != 0)
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)
        system_boot["validity_macro_f1"] = f1.mean(axis=1)
        boot[name] = system_boot
    delta_full = boot["full_diversity_4200"]["full_operation_exact_rate"] - boot["candidate_v2_3850"]["full_operation_exact_rate"]

    report = {
        "analysis_label": args.analysis_label,
        "commands": len(frame),
        "participants": len(participants),
        "bootstrap": {"unit": "participant_code", "replicates": BOOTSTRAPS, "seed": SEED, "interval": "percentile_95"},
        "systems": {},
        "paired_full_operation_delta_full_minus_v2": {
            "point": metrics(frame, "full")["full_operation_exact_rate"] - metrics(frame, "v2")["full_operation_exact_rate"],
            "participant_cluster_bootstrap_95_ci": percentile(delta_full),
        },
    }
    for name, prefix in SYSTEMS.items():
        point = metrics(frame, prefix)
        report["systems"][name] = {metric: {"point": value, "participant_cluster_bootstrap_95_ci": percentile(boot[name][metric])} for metric, value in point.items()}

    per_rows = []
    for validity, subset in frame.groupby("validity", sort=True):
        row = {"gold_validity": validity, "commands": len(subset), "participants": subset["participant_code"].nunique()}
        for name, prefix in SYSTEMS.items():
            row[f"{name}_validity_accuracy"] = subset[f"{prefix}_final_validity"].eq(subset["validity"]).mean()
            row[f"{name}_full_operation_exact_rate"] = subset[f"{prefix}_full_exact"].mean()
            row[f"{name}_executions"] = subset[f"{prefix}_final_validity"].eq("valid").sum()
        per_rows.append(row)
    per_validity = pd.DataFrame(per_rows)

    unsafe_parts = []
    for name, prefix in SYSTEMS.items():
        execute = frame[f"{prefix}_final_validity"].eq("valid")
        unsafe = execute & (~frame["validity"].eq("valid") | ~frame[f"{prefix}_slot_exact"])
        part = frame.loc[unsafe].copy()
        part.insert(0, "system", name)
        part.insert(1, "unsafe_reason", np.where(~part["validity"].eq("valid"), "executed_gold_invalid", "wrong_operation_on_gold_valid"))
        unsafe_parts.append(part)
    unsafe_frame = pd.concat(unsafe_parts, ignore_index=True) if unsafe_parts else pd.DataFrame()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    stats_path = output / "statistical_analysis.json"
    per_path = output / "per_validity.csv"
    unsafe_path = output / "unsafe_executions.csv"
    stats_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    per_validity.to_csv(per_path, index=False, encoding="utf-8-sig")
    unsafe_frame.to_csv(unsafe_path, index=False, encoding="utf-8-sig")

    headers = list(per_validity.columns)
    table_lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in per_validity.itertuples(index=False, name=None):
        table_lines.append("| " + " | ".join(f"{value:.4f}" if isinstance(value, float) else str(value) for value in row) + " |")
    lines = [f"# {args.analysis_label}", "", f"Commands: {len(frame)}; participants: {len(participants)}; participant-cluster bootstrap replicates: {BOOTSTRAPS}.", "", "## Per-validity results", "", *table_lines, "", "## Unsafe executions", "", f"Candidate V2: {(unsafe_frame['system'] == 'candidate_v2_3850').sum()}; full-diversity: {(unsafe_frame['system'] == 'full_diversity_4200').sum()}."]
    (output / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {"replay_sha256": digest(replay_path), "statistics_sha256": digest(stats_path), "per_validity_sha256": digest(per_path), "unsafe_sha256": digest(unsafe_path), "runner_sha256": digest(Path(__file__))}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
