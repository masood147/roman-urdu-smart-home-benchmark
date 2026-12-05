"""Paired comparison of v1.2 mBERT and XLM-R validation predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/phase2/v1_2_transformer_baselines"
MBERT = BASE / "mbert_base_validity_seed2026_e1/validation_predictions.csv"
XLMR = BASE / "xlmr_base_validity_seed2026_e1/validation_predictions.csv"
OUTPUT = BASE / "paired_comparison.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    mbert = pd.read_csv(MBERT, dtype=str, keep_default_na=False)
    xlmr = pd.read_csv(XLMR, dtype=str, keep_default_na=False)
    merged = mbert.merge(
        xlmr[["command_id", "gold_label", "predicted_label"]],
        on=["command_id", "gold_label"],
        suffixes=("_mbert", "_xlmr"),
        validate="one_to_one",
    )
    if len(merged) != 900:
        raise ValueError(f"Expected 900 paired rows, found {len(merged)}")
    m_correct = merged["gold_label"] == merged["predicted_label_mbert"]
    x_correct = merged["gold_label"] == merged["predicted_label_xlmr"]
    m_only = int((m_correct & ~x_correct).sum())
    x_only = int((~m_correct & x_correct).sum())
    exact_p = float(binomtest(min(m_only, x_only), m_only + x_only, 0.5, alternative="two-sided").pvalue)

    labels = sorted(merged["gold_label"].unique())
    metrics = {
        "mbert_accuracy": float(accuracy_score(merged["gold_label"], merged["predicted_label_mbert"])),
        "xlmr_accuracy": float(accuracy_score(merged["gold_label"], merged["predicted_label_xlmr"])),
        "mbert_macro_f1": float(f1_score(merged["gold_label"], merged["predicted_label_mbert"], labels=labels, average="macro")),
        "xlmr_macro_f1": float(f1_score(merged["gold_label"], merged["predicted_label_xlmr"], labels=labels, average="macro")),
    }
    metrics["accuracy_difference_mbert_minus_xlmr"] = metrics["mbert_accuracy"] - metrics["xlmr_accuracy"]
    metrics["macro_f1_difference_mbert_minus_xlmr"] = metrics["mbert_macro_f1"] - metrics["xlmr_macro_f1"]

    groups = sorted(merged["semantic_group_id"].unique())
    if len(groups) != 75:
        raise ValueError(f"Expected 75 validation groups, found {len(groups)}")
    group_differences = []
    for group in groups:
        part = merged[merged["semantic_group_id"] == group]
        if len(part) != 12:
            raise ValueError(f"Expected 12 commands in group {group}, found {len(part)}")
        group_differences.append(
            (part["gold_label"] == part["predicted_label_mbert"]).mean()
            - (part["gold_label"] == part["predicted_label_xlmr"]).mean()
        )
    group_differences = np.asarray(group_differences, dtype=float)
    rng = np.random.default_rng(2026)
    sampled_indices = rng.integers(0, len(groups), size=(20000, len(groups)))
    differences = group_differences[sampled_indices].mean(axis=1)
    interval = np.quantile(differences, [0.025, 0.975]).tolist()

    output = {
        "evidence_tier": "development_validation_only",
        "paired_commands": len(merged),
        "semantic_groups": len(groups),
        "metrics": metrics,
        "discordant_pairs": {"mbert_only_correct": m_only, "xlmr_only_correct": x_only},
        "paired_exact_mcnemar_p": exact_p,
        "group_cluster_bootstrap": {
            "replicates": 20000,
            "seed": 2026,
            "accuracy_difference_95_percentile_interval": interval,
        },
        "inputs": {"mbert_sha256": digest(MBERT), "xlmr_sha256": digest(XLMR)},
        "locked_test_used": False,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
