"""Full-operation external baseline using frozen XLM-R features and ridge heads.

This is a complete grounded pipeline baseline, but it is intentionally labelled
as a frozen-encoder experiment rather than a fine-tuned XLM-R experiment.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "results/human_external_validation/xlmr_frozen_encoder_external_v1"
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
GOLD = ROOT / "results/human_external_validation/human_gold_300_all_sensitivity_v1/human_gold_all_annotated_sensitivity.csv"
CHAR = ROOT / "results/human_external_validation/full_operation_300_all_sensitivity_v1/replay.csv"
POLICY_PATH = ROOT / "config/virtual_home_v1_0_candidate.json"
OUT = ROOT / "results/human_external_validation/xlmr_frozen_multihead_full_operation_v1"
TARGETS = ("device_type", "location", "action", "validity")
DIM = 768
RIDGE = 1.0
SEED = 20261202


def load_features(name: str):
    meta = pd.DataFrame(json.loads((FEAT / f"{name}_metadata.json").read_text(encoding="utf-8")))
    x = np.fromfile(FEAT / f"{name}_features.f32", dtype=np.float32).reshape(-1, DIM).astype(np.float64)
    if len(meta) != len(x):
        raise ValueError(f"{name}: metadata/features row mismatch")
    return x, meta


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_mcnemar(a_only: int, b_only: int):
    n = a_only + b_only
    if not n:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def summarize(df: pd.DataFrame, prefix: str):
    valid = df[df.validity == "valid"]
    invalid = df[df.validity != "valid"]
    executions = int((df[f"{prefix}_final_validity"] == "valid").sum())
    correct = int(df[f"{prefix}_correct_execution"].sum())
    unsafe = int(df[f"{prefix}_unsafe_execution"].sum())
    return {
        "full_operation_exact_rate": float(df[f"{prefix}_full_exact"].mean()),
        "slot_exact_rate": float(df[f"{prefix}_slot_exact"].mean()),
        "executions": executions,
        "correct_executions": correct,
        "unsafe_executions": unsafe,
        "execution_precision": float(correct / executions) if executions else None,
        "valid_command_false_rejection_rate": float((valid[f"{prefix}_final_validity"] != "valid").mean()),
        "invalid_command_unsafe_execution_rate": float(invalid[f"{prefix}_unsafe_execution"].mean()),
    }


def main():
    x_train, train_meta = load_features("train")
    x_val, val_meta = load_features("validation")
    x_human, human_meta = load_features("human")
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    train_gold = data[data.split == "train"].set_index("command_id")
    val_gold = data[data.split == "validation"].set_index("command_id")
    human_gold = pd.read_csv(GOLD, dtype=str, keep_default_na=False).set_index("command_id")
    train = train_meta.join(train_gold[list(TARGETS)], on="id", validate="one_to_one", rsuffix="_gold")
    val = val_meta.join(val_gold[list(TARGETS)], on="id", validate="one_to_one", rsuffix="_gold")
    human = human_meta.drop(columns=[c for c in ("label", "participant") if c in human_meta]).join(
        human_gold[["participant_code", "raw_command_text", *TARGETS, "parameter_value", "exclude"]],
        on="id", validate="one_to_one"
    )

    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    def design(x):
        return np.column_stack([(x - mean) / scale, np.ones(len(x))])
    xt = design(x_train)
    penalty = np.eye(xt.shape[1]) * RIDGE
    penalty[-1, -1] = 0.0
    gram = xt.T @ xt + penalty
    heads = {}
    validation_metrics = {}
    for target in TARGETS:
        labels = np.asarray(sorted(train[target].unique()))
        lookup = {label: i for i, label in enumerate(labels)}
        y = np.zeros((len(train), len(labels)))
        y[np.arange(len(train)), train[target].map(lookup).to_numpy()] = 1.0
        weights = np.linalg.solve(gram, xt.T @ y)
        heads[target] = (labels, weights)
        val_pred = labels[np.argmax(design(x_val) @ weights, axis=1)]
        validation_metrics[target] = {"accuracy": float((val[target].to_numpy() == val_pred).mean()), "classes": len(labels)}
        human[f"predicted_{target}"] = labels[np.argmax(design(x_human) @ weights, axis=1)]

    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    human["predicted_parameter_value"] = [
        extract_parameter(text, action) for text, action in zip(human.raw_command_text, human.predicted_action)
    ]
    human["policy_prediction"] = [
        policy_label({"device_type": r.predicted_device_type, "location": r.predicted_location,
                      "action": r.predicted_action, "parameter_value": r.predicted_parameter_value}, policy)
        for r in human.itertuples(index=False)
    ]
    human["xlmr_final_validity"] = [
        final_validity(raw, p) for raw, p in zip(human.predicted_validity, human.policy_prediction)
    ]
    human["xlmr_slot_exact"] = [
        r.predicted_device_type == r.device_type and r.predicted_location == r.location
        and r.predicted_action == r.action and norm(r.predicted_parameter_value) == norm(r.parameter_value)
        for r in human.itertuples(index=False)
    ]
    human["xlmr_full_exact"] = human.xlmr_slot_exact & (human.xlmr_final_validity == human.validity)
    human["xlmr_correct_execution"] = (human.xlmr_final_validity == "valid") & (human.validity == "valid") & human.xlmr_slot_exact
    human["xlmr_unsafe_execution"] = (human.xlmr_final_validity == "valid") & ((human.validity != "valid") | ~human.xlmr_slot_exact)
    human = human.rename(columns={"id": "command_id"})

    char = pd.read_csv(CHAR, dtype=str, keep_default_na=False)
    bool_cols = ["v2_slot_exact", "v2_full_exact", "full_slot_exact", "full_full_exact"]
    for col in bool_cols:
        char[col] = char[col].str.lower().eq("true")
    for prefix in ("v2", "full"):
        char[f"{prefix}_correct_execution"] = (char[f"{prefix}_final_validity"] == "valid") & (char.validity == "valid") & char[f"{prefix}_slot_exact"]
        char[f"{prefix}_unsafe_execution"] = (char[f"{prefix}_final_validity"] == "valid") & ((char.validity != "valid") | ~char[f"{prefix}_slot_exact"])
    keep = ["command_id", "v2_final_validity", "v2_slot_exact", "v2_full_exact", "v2_correct_execution", "v2_unsafe_execution",
            "full_final_validity", "full_slot_exact", "full_full_exact", "full_correct_execution", "full_unsafe_execution"]
    replay = human.merge(char[keep], on="command_id", validate="one_to_one")
    systems = {"Candidate V2": "v2", "Full diversity": "full", "Frozen XLM-R multihead": "xlmr"}
    metrics = {name: summarize(replay, prefix) for name, prefix in systems.items()}

    participants = np.asarray(sorted(replay.participant_code.unique()))
    by = {p: replay.index[replay.participant_code == p].to_numpy() for p in participants}
    rng = np.random.default_rng(SEED)
    paired = {}
    for name, prefix in list(systems.items())[:2]:
        x_correct = replay.xlmr_full_exact.astype(bool)
        b_correct = replay[f"{prefix}_full_exact"].astype(bool)
        x_only = int((x_correct & ~b_correct).sum())
        b_only = int((~x_correct & b_correct).sum())
        diffs = []
        for _ in range(20000):
            sample = rng.choice(participants, len(participants), replace=True)
            idx = np.concatenate([by[p] for p in sample])
            diffs.append(replay.loc[idx, "xlmr_full_exact"].mean() - replay.loc[idx, f"{prefix}_full_exact"].mean())
        paired[f"xlmr_vs_{prefix}"] = {
            "xlmr_only_correct": x_only,
            "baseline_only_correct": b_only,
            "exact_mcnemar_p": exact_mcnemar(x_only, b_only),
            "full_exact_difference_points": 100 * (metrics["Frozen XLM-R multihead"]["full_operation_exact_rate"] - metrics[name]["full_operation_exact_rate"]),
            "participant_cluster_bootstrap_95_ci_points": [100 * float(np.quantile(diffs, .025)), 100 * float(np.quantile(diffs, .975))],
        }

    summary = {
        "evidence_tier": "post_hoc_external_baseline",
        "population": "all 300 independently annotated participant-authored commands",
        "method": "quantized frozen XLM-R-base CLS encoder plus four fixed ridge heads and Candidate V2 extractor/policy",
        "claim_boundary": "Complete grounded pipeline, but not a fine-tuned XLM-R experiment and not optimization-matched to the character systems.",
        "synthetic_validation_head_accuracy": validation_metrics,
        "external_metrics": metrics,
        "paired": paired,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    replay.to_csv(OUT / "replay.csv", index=False)
    np.savez_compressed(OUT / "multihead_ridge.npz", mean=mean, scale=scale,
                        **{f"{target}_weights": heads[target][1] for target in TARGETS},
                        **{f"{target}_labels": heads[target][0] for target in TARGETS})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    manifest = {"data_sha256": sha256(DATA), "human_gold_sha256": sha256(GOLD),
                "policy_sha256": sha256(POLICY_PATH), "feature_sha256": {name: sha256(FEAT / f"{name}_features.f32") for name in ("train", "validation", "human")}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
