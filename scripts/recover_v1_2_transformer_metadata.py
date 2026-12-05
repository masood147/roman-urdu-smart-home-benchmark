"""Recover final metadata when training completed but report serialization failed."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target", choices=["action", "device_type", "location", "validity"], required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    predictions_path = run_dir / "validation_predictions.csv"
    state_path = run_dir / "checkpoints/checkpoint-525/trainer_state.json"
    if not predictions_path.is_file() or not state_path.is_file() or not (run_dir / "best_model").is_dir():
        raise FileNotFoundError("Completed predictions, trainer state, or best model is missing")

    frame = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    frame[args.target] = frame[args.target].replace("", "__none__")
    labels = sorted(frame.loc[frame["split"] == "train", args.target].unique())
    predictions = pd.read_csv(predictions_path, dtype=str, keep_default_na=False)
    if len(predictions) != 900 or predictions["command_id"].duplicated().any():
        raise ValueError("Recovered predictions must contain 900 unique validation commands")
    expected = frame[frame["split"] == "validation"][["command_id", args.target]].rename(columns={args.target: "gold_label"})
    check = predictions.merge(expected, on="command_id", suffixes=("_saved", "_expected"), validate="one_to_one")
    if not (check["gold_label_saved"] == check["gold_label_expected"]).all():
        raise ValueError("Saved gold labels do not match the frozen development file")

    gold = predictions["gold_label"]
    predicted = predictions["predicted_label"]
    precision, recall, f1, _ = precision_recall_fscore_support(gold, predicted, labels=labels, average="macro", zero_division=0)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    evaluation = next(item for item in reversed(state["log_history"]) if "eval_loss" in item)
    report = classification_report(gold, predicted, labels=labels, target_names=labels, output_dict=True, zero_division=0)
    matrix = confusion_matrix(gold, predicted, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(run_dir / "confusion_matrix.csv", encoding="utf-8")
    metrics = {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "validation_loss": float(evaluation["eval_loss"]),
    }
    metadata = {
        "evidence_tier": "development_validation_only",
        "recovered_after_reporting_only_failure": True,
        "recovery_reason": "classification_report required an explicit full label list because one trained class was absent from validation",
        "dataset": str(DATA.relative_to(ROOT)),
        "dataset_sha256": digest(DATA),
        "training_script_sha256_after_reporting_fix": digest(ROOT / "scripts/run_v1_2_transformer_baseline.py"),
        "recovery_script_sha256": digest(Path(__file__)),
        "model_id": "mbert_base",
        "checkpoint": "bert-base-multilingual-cased",
        "target": args.target,
        "labels": labels,
        "counts": frame["split"].value_counts().sort_index().to_dict(),
        "semantic_group_disjoint": True,
        "locked_test_opened": False,
        "locked_test_predicted": False,
        "configuration": {"seed": 2026, "epochs": 1.0, "batch_size": 8, "learning_rate": 2e-5, "max_length": 96, "threads": 6},
        "metrics": metrics,
        "classification_report": report,
        "trainer_state": {"best_global_step": state["best_global_step"], "best_metric": state["best_metric"], "log_history": state["log_history"]},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "transformers": __import__("transformers").__version__},
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "metrics": metrics, "locked_test_opened": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
