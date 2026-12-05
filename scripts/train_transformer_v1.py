"""Train Phase 2 transformer development classifiers without reading protected-test text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "model_benchmark_v1_0.json"
DEFAULT_DATA = ROOT / "data" / "v1_0" / "frozen" / "synthetic_v1_0_freeze_2" / "development_commands.csv"
ALLOWED_MODELS = {"mbert_base", "xlmr_base"}


def development_preflight(data_path: Path, model_id: str) -> tuple[dict, dict[str, int]]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config["status"] != "approved_development_training":
        raise PermissionError("Transformer training is blocked pending approved adjudicated development data")
    if config.get("test_locked") is not True:
        raise PermissionError("Protected-test lock is not active")
    if model_id not in ALLOWED_MODELS:
        raise ValueError(f"Unsupported or unverified model_id: {model_id}")
    if not data_path.is_file():
        raise FileNotFoundError("Approved development-only dataset does not exist")
    counts = {"train": 0, "validation": 0}
    with data_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"command_text", "action", "validity", "split", "adjudication_status"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Development dataset missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            if row["split"] == "test":
                raise PermissionError("Protected-test row found in development-only dataset")
            if row["split"] not in counts:
                raise ValueError(f"Unexpected split in development dataset: {row['split']}")
            if row["adjudication_status"] not in {"not_required", "resolved"}:
                raise ValueError("Unresolved or excluded annotation in development dataset")
            if not row["command_text"].strip() or not row["validity"]:
                raise ValueError("Development row has missing text or validity target")
            counts[row["split"]] += 1
    if not all(counts.values()):
        raise ValueError("Both train and validation rows are required")
    model = next(item for item in config["transformer_models"] if item["id"] == model_id)
    if not model.get("checkpoint"):
        raise ValueError("Model checkpoint is not verified")
    return model, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", choices=sorted(ALLOWED_MODELS), required=True)
    parser.add_argument("--target", choices=["action", "validity"], required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "phase2" / "transformer_development_freeze_2")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()
    try:
        model_spec, counts = development_preflight(args.data, args.model)
    except (PermissionError, FileNotFoundError, ValueError) as error:
        print(f"Training refused: {error}")
        return 1

    # Heavy dependencies and checkpoint access occur only after every data/authorization gate passes.
    import numpy as np
    import pandas as pd
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    frame = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    labels = sorted(frame[args.target].unique())
    label_to_id = {label: index for index, label in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(model_spec["checkpoint"], use_fast=True)

    def make_dataset(split: str):
        part = frame[frame["split"] == split][["command_text", args.target]].copy()
        part["label"] = part[args.target].map(label_to_id)
        dataset = Dataset.from_pandas(part[["command_text", "label"]], preserve_index=False)
        return dataset.map(lambda batch: tokenizer(batch["command_text"], truncation=True, max_length=128), batched=True, remove_columns=["command_text"])

    train_data = make_dataset("train")
    validation_data = make_dataset("validation")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_spec["checkpoint"], num_labels=len(labels), id2label={value: key for key, value in label_to_id.items()}, label2id=label_to_id,
    )

    def metrics(prediction):
        predicted = np.argmax(prediction.predictions, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(prediction.label_ids, predicted, average="macro", zero_division=0)
        return {"accuracy": accuracy_score(prediction.label_ids, predicted), "macro_precision": precision, "macro_recall": recall, "macro_f1": f1}

    run_dir = args.output / f"{args.model}_{args.target}_seed{args.seed}"
    training_args = TrainingArguments(
        output_dir=str(run_dir), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, learning_rate=args.learning_rate, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="macro_f1",
        greater_is_better=True, seed=args.seed, data_seed=args.seed, report_to=[], save_total_limit=1,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_data, eval_dataset=validation_data, processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics)
    trainer.train()
    evaluation = trainer.evaluate()
    trainer.save_model(str(run_dir / "best_model"))
    tokenizer.save_pretrained(str(run_dir / "best_model"))
    metadata = {
        "run_type": "development_only", "model_id": args.model, "checkpoint": model_spec["checkpoint"],
        "target": args.target, "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "counts": counts, "labels": labels,
        "validation_metrics": evaluation, "protected_test_read": False, "protected_test_predicted": False,
        "development_data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "library_versions": {"torch": __import__("torch").__version__, "transformers": __import__("transformers").__version__},
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"Transformer development run complete: {args.model}/{args.target}; protected test not read or predicted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
