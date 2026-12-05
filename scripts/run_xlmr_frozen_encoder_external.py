"""Evaluate a frozen XLM-R encoder with a fixed ridge validity head.

The encoder is never fine-tuned. The ridge regularization (1.0) and decision
rule are fixed before looking at participant-authored commands.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "results/human_external_validation/xlmr_frozen_encoder_external_v1"
CHAR = ROOT / "results/human_external_validation/full_operation_300_all_sensitivity_v1/replay.csv"
MBERT = ROOT / "results/human_external_validation/mbert_external_validity_numpy_v1/replay.csv"
OUT = ROOT / "results/human_external_validation/xlmr_frozen_ridge_external_v1"
DIM = 768
RIDGE = 1.0
SEED = 20261202


def load_split(name: str):
    meta = json.loads((FEATURES / f"{name}_metadata.json").read_text(encoding="utf-8"))
    x = np.fromfile(FEATURES / f"{name}_features.f32", dtype=np.float32).reshape(-1, DIM)
    if len(x) != len(meta):
        raise ValueError(f"{name}: {len(x)} features for {len(meta)} metadata rows")
    return x.astype(np.float64), pd.DataFrame(meta)


def macro_f1(gold, pred, labels):
    scores = []
    for label in labels:
        tp = int(((gold == label) & (pred == label)).sum())
        fp = int(((gold != label) & (pred == label)).sum())
        fn = int(((gold == label) & (pred != label)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(scores))


def metrics(gold, pred, labels):
    return {"accuracy": float((gold == pred).mean()), "macro_f1": macro_f1(gold, pred, labels)}


def exact_mcnemar(a_only, b_only):
    n = a_only + b_only
    if not n:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    x_train, train = load_split("train")
    x_val, val = load_split("validation")
    x_human, human = load_split("human")
    labels = sorted(train["label"].unique())
    label_to_id = {label: i for i, label in enumerate(labels)}

    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-8] = 1.0

    def design(x):
        z = (x - mean) / scale
        return np.column_stack([z, np.ones(len(z))])

    xt = design(x_train)
    y = np.zeros((len(train), len(labels)), dtype=np.float64)
    y[np.arange(len(train)), train["label"].map(label_to_id).to_numpy()] = 1.0
    penalty = np.eye(xt.shape[1]) * RIDGE
    penalty[-1, -1] = 0.0
    weights = np.linalg.solve(xt.T @ xt + penalty, xt.T @ y)

    def predict(x):
        return np.asarray(labels)[np.argmax(design(x) @ weights, axis=1)]

    train_pred, val_pred, human_pred = predict(x_train), predict(x_val), predict(x_human)
    human = human.rename(columns={"id": "command_id", "participant": "participant_code", "label": "validity"})
    human["xlmr_validity"] = human_pred
    char = pd.read_csv(CHAR, dtype=str, keep_default_na=False)
    mbert = pd.read_csv(MBERT, dtype=str, keep_default_na=False)
    replay = human.merge(
        char[["command_id", "validity", "v2_validity", "full_validity"]],
        on=["command_id", "validity"], validate="one_to_one"
    ).merge(
        mbert[["command_id", "predicted_validity"]], on="command_id", validate="one_to_one"
    ).rename(columns={"predicted_validity": "mbert_validity"})

    systems = {
        "Candidate V2": "v2_validity",
        "Full diversity": "full_validity",
        "mBERT": "mbert_validity",
        "Frozen XLM-R + ridge": "xlmr_validity",
    }
    external_metrics = {name: metrics(replay.validity, replay[col], labels) for name, col in systems.items()}
    rng = np.random.default_rng(SEED)
    participants = np.array(sorted(replay.participant_code.unique()))
    by_participant = {p: replay.index[replay.participant_code == p].to_numpy() for p in participants}
    paired = {}
    xlmr_correct = replay.validity == replay.xlmr_validity
    for name, col in list(systems.items())[:-1]:
        baseline_correct = replay.validity == replay[col]
        x_only = int((xlmr_correct & ~baseline_correct).sum())
        b_only = int((~xlmr_correct & baseline_correct).sum())
        diffs = []
        for _ in range(20000):
            sample = rng.choice(participants, size=len(participants), replace=True)
            idx = np.concatenate([by_participant[p] for p in sample])
            gold = replay.loc[idx, "validity"].to_numpy()
            diffs.append((gold == replay.loc[idx, "xlmr_validity"].to_numpy()).mean() -
                         (gold == replay.loc[idx, col].to_numpy()).mean())
        diffs = np.asarray(diffs)
        paired[f"xlmr_vs_{name.lower().replace(' ', '_')}"] = {
            "xlmr_only_correct": x_only,
            "baseline_only_correct": b_only,
            "exact_mcnemar_p": exact_mcnemar(x_only, b_only),
            "accuracy_difference_points": 100 * (external_metrics["Frozen XLM-R + ridge"]["accuracy"] - external_metrics[name]["accuracy"]),
            "participant_cluster_bootstrap_95_ci_points": [100 * float(np.quantile(diffs, .025)), 100 * float(np.quantile(diffs, .975))],
        }

    summary = {
        "method": "frozen quantized XLM-R-base encoder CLS features plus fixed multiclass ridge head",
        "claim_boundary": "This is not a fine-tuned XLM-R experiment.",
        "ridge_regularization": RIDGE,
        "encoder_fine_tuning": False,
        "synthetic_development": {
            "train_commands": len(train), "validation_commands": len(val),
            "train_metrics": metrics(train.label.to_numpy(), train_pred, labels),
            "validation_metrics": metrics(val.label.to_numpy(), val_pred, labels),
        },
        "external_population": "all 300 independently annotated participant-authored commands from 100 participants",
        "external_endpoint": "raw six-class validity classification",
        "external_metrics": external_metrics,
        "paired": paired,
        "interpretation": "Report paired uncertainty; numerical differences alone do not establish superiority.",
        "provenance": {
            "feature_encoder": json.loads((FEATURES / "encoder_provenance.json").read_text(encoding="utf-8")),
            "feature_file_sha256": {name: sha256(FEATURES / f"{name}_features.f32") for name in ("train", "validation", "human")},
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    replay.to_csv(OUT / "replay.csv", index=False)
    np.savez_compressed(OUT / "ridge_head.npz", mean=mean, scale=scale, weights=weights, labels=np.asarray(labels))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
