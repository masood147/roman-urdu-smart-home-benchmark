"""Run saved Phase-2 models once on the frozen 3,000-command benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "data" / "v1_0" / "frozen" / "synthetic_v1_0_freeze_2"
DEVELOPMENT = FREEZE / "development_commands.csv"
TEST = FREEZE / "held_out_test_commands.csv"
MANIFEST = FREEZE / "freeze_manifest.json"
AUTHORIZATION = FREEZE / "final_test_authorization.json"
CLASSICAL = ROOT / "results" / "phase2" / "classical_development_freeze_2"
MBERT = ROOT / "results" / "phase2" / "transformer_development_freeze_2_compat_4x" / "mbert_base_validity_seed2026" / "best_model"
OUTPUT = ROOT / "results" / "phase2" / "final_synthetic_v1_0_freeze_2"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_gate() -> tuple[dict, dict]:
    freeze = json.loads(MANIFEST.read_text(encoding="utf-8"))
    authorization = json.loads(AUTHORIZATION.read_text(encoding="utf-8"))
    if freeze.get("freeze_id") != "synthetic-v1.0-freeze-2":
        raise PermissionError("Unexpected freeze")
    if digest(DEVELOPMENT) != freeze["development"]["sha256"]:
        raise PermissionError("Development data hash mismatch")
    if digest(TEST) != freeze["held_out_test"]["sha256"]:
        raise PermissionError("Held-out data hash mismatch")
    if authorization.get("freeze_id") != freeze["freeze_id"] or authorization.get("consumed") is not False:
        raise PermissionError("Final authorization is absent, mismatched, or already consumed")
    if OUTPUT.exists():
        raise PermissionError("Final output already exists; rerun refused")
    return freeze, authorization


def metric_block(gold: list[str], predicted: list[str]) -> dict:
    labels = sorted(set(gold) | set(predicted))
    return {
        "commands": len(gold),
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": classification_report(gold, predicted, output_dict=True, zero_division=0)["macro avg"]["f1-score"],
        "classification_report": classification_report(gold, predicted, output_dict=True, zero_division=0),
        "labels": labels,
        "confusion_matrix": confusion_matrix(gold, predicted, labels=labels).tolist(),
    }


def main() -> int:
    freeze, authorization = verify_gate()
    development = pd.read_csv(DEVELOPMENT, dtype=str, keep_default_na=False)
    test = pd.read_csv(TEST, dtype=str, keep_default_na=False)
    frame = pd.concat([development, test], ignore_index=True)
    if len(frame) != 3000 or frame["semantic_group_id"].nunique() != 500:
        raise ValueError("Frozen benchmark count mismatch")
    if frame.groupby("semantic_group_id")["split"].nunique().max() != 1:
        raise ValueError("Semantic-group split leakage detected")

    OUTPUT.mkdir(parents=True)
    predictions: dict[str, list[str]] = {}
    model_targets = {
        "word_tfidf_logreg_action": "action",
        "word_tfidf_logreg_validity": "validity",
        "char_tfidf_linear_svm_action": "action",
        "char_tfidf_linear_svm_validity": "validity",
    }
    for model_id in model_targets:
        model = joblib.load(CLASSICAL / f"{model_id}.joblib")
        predictions[model_id] = [str(value) for value in model.predict(frame["command_text"])]

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MBERT, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MBERT, local_files_only=True)
    model.eval()
    mbert_predictions: list[str] = []
    texts = frame["command_text"].tolist()
    with torch.no_grad():
        for start in range(0, len(texts), 32):
            encoded = tokenizer(texts[start:start + 32], padding=True, truncation=True, max_length=96, return_tensors="pt")
            indices = model(**encoded).logits.argmax(dim=-1).tolist()
            mbert_predictions.extend(model.config.id2label[index] for index in indices)
    predictions["mbert_base_validity"] = mbert_predictions
    model_targets["mbert_base_validity"] = "validity"

    summary = {
        "run_type": "single_final_frozen_evaluation",
        "freeze_id": freeze["freeze_id"],
        "authorization_id": authorization["authorization_id"],
        "commands": len(frame),
        "semantic_groups": frame["semantic_group_id"].nunique(),
        "split_counts": frame["split"].value_counts().sort_index().to_dict(),
        "post_test_tuning_prohibited": True,
        "models": {},
    }
    for model_id, predicted in predictions.items():
        target = model_targets[model_id]
        summary["models"][model_id] = {"target": target, "splits": {}}
        for split in ("train", "validation", "test"):
            mask = frame["split"].eq(split).tolist()
            gold = [value for value, keep in zip(frame[target], mask) if keep]
            pred = [value for value, keep in zip(predicted, mask) if keep]
            summary["models"][model_id]["splits"][split] = metric_block(gold, pred)

    prediction_path = OUTPUT / "predictions.csv"
    columns = ["command_id", "semantic_group_id", "split", "command_text", "action", "validity"] + list(predictions)
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for index, row in frame.iterrows():
            record = {name: row[name] for name in columns[:6]}
            record.update({model_id: values[index] for model_id, values in predictions.items()})
            writer.writerow(record)
    (OUTPUT / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    run_manifest = {
        "freeze_manifest_sha256": digest(MANIFEST),
        "development_sha256": digest(DEVELOPMENT),
        "held_out_test_sha256": digest(TEST),
        "predictions_sha256": digest(prediction_path),
        "metrics_sha256": digest(OUTPUT / "metrics.json"),
        "models_evaluated": list(predictions),
        "held_out_predicted": True,
        "authorization_consumed": True,
    }
    (OUTPUT / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    authorization["consumed"] = True
    authorization["result_manifest"] = str((OUTPUT / "run_manifest.json").relative_to(ROOT))
    AUTHORIZATION.write_text(json.dumps(authorization, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Final Phase-2 evaluation complete: 3,000 commands; authorization consumed; rerun locked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
