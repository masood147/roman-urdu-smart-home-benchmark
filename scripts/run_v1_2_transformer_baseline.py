"""Fine-tune a multilingual encoder on the v1.2 development split only.

The locked test file is never opened. Model selection and all reported metrics in
this script use the 4,200-command train and 900-command validation partitions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

# The approved checkpoints are already cached. Prevent library-side metadata
# probes from making a nominally local run depend on network availability.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
OUT = ROOT / "results/phase2/v1_2_transformer_baselines"
MODELS = {
    "mbert_base": "bert-base-multilingual-cased",
    "xlmr_base": "xlm-roberta-base",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EncodedTextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int):
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def validate_development_frame(frame: pd.DataFrame) -> dict[str, int]:
    required = {"command_id", "command_text", "semantic_group_id", "action", "validity", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if set(frame["split"]) != {"train", "validation"}:
        raise ValueError("Development file must contain only train and validation partitions")
    if frame["command_id"].duplicated().any():
        raise ValueError("Duplicate command identifiers detected")
    train_groups = set(frame.loc[frame["split"] == "train", "semantic_group_id"])
    validation_groups = set(frame.loc[frame["split"] == "validation", "semantic_group_id"])
    if train_groups & validation_groups:
        raise ValueError("Semantic-group leakage detected between train and validation")
    return frame["split"].value_counts().sort_index().to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--target", choices=["action", "device_type", "location", "validity"], default="validity")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    frame = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    counts = validate_development_frame(frame)
    # Invalid or malformed commands can intentionally have no action/location.
    # Give that empty gold value an explicit, serializable class label.
    frame[args.target] = frame[args.target].replace("", "__none__")
    labels = sorted(frame.loc[frame["split"] == "train", args.target].unique())
    label_to_id = {label: index for index, label in enumerate(labels)}
    unseen = sorted(set(frame.loc[frame["split"] == "validation", args.target]) - set(labels))
    if unseen:
        raise ValueError(f"Validation contains unseen labels: {unseen}")

    checkpoint = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        use_fast=True,
        local_files_only=True,
        fix_mistral_regex=False,  # mBERT and XLM-R are not Mistral-family tokenizers.
    )
    train = frame[frame["split"] == "train"].reset_index(drop=True)
    validation = frame[frame["split"] == "validation"].reset_index(drop=True)
    train_data = EncodedTextDataset(
        train["command_text"].tolist(), train[args.target].map(label_to_id).tolist(), tokenizer, args.max_length
    )
    validation_data = EncodedTextDataset(
        validation["command_text"].tolist(), validation[args.target].map(label_to_id).tolist(), tokenizer, args.max_length
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=len(labels),
        id2label={value: key for key, value in label_to_id.items()},
        label2id=label_to_id,
        local_files_only=True,
    )

    def compute_metrics(prediction) -> dict[str, float]:
        predicted = np.argmax(prediction.predictions, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            prediction.label_ids, predicted, average="macro", zero_division=0
        )
        return {
            "accuracy": accuracy_score(prediction.label_ids, predicted),
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1,
        }

    run_dir = OUT / f"{args.model}_{args.target}_seed{args.seed}_e{args.epochs:g}"
    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=args.seed,
        data_seed=args.seed,
        report_to=[],
        save_total_limit=1,
        dataloader_num_workers=0,
        use_cpu=True,
        logging_steps=50,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    started = time.time()
    train_result = trainer.train()
    prediction = trainer.predict(validation_data)
    elapsed = time.time() - started
    predicted_ids = np.argmax(prediction.predictions, axis=-1)
    gold_ids = prediction.label_ids
    metrics = compute_metrics(prediction)
    metrics.update({"validation_loss": float(prediction.metrics["test_loss"]), "elapsed_seconds": elapsed})

    run_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(run_dir / "best_model"))
    tokenizer.save_pretrained(str(run_dir / "best_model"))
    predictions = validation[["command_id", "semantic_group_id", "command_text", args.target]].copy()
    predictions = predictions.rename(columns={args.target: "gold_label"})
    predictions["predicted_label"] = [labels[index] for index in predicted_ids]
    predictions["correct"] = predictions["gold_label"] == predictions["predicted_label"]
    predictions.to_csv(run_dir / "validation_predictions.csv", index=False, encoding="utf-8")
    report = classification_report(
        gold_ids,
        predicted_ids,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(gold_ids, predicted_ids, labels=list(range(len(labels))))
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(run_dir / "confusion_matrix.csv", encoding="utf-8")

    metadata = {
        "evidence_tier": "development_validation_only",
        "dataset": str(DATA.relative_to(ROOT)),
        "dataset_sha256": sha256(DATA),
        "script_sha256": sha256(Path(__file__)),
        "model_id": args.model,
        "checkpoint": checkpoint,
        "target": args.target,
        "labels": labels,
        "counts": counts,
        "semantic_group_disjoint": True,
        "locked_test_opened": False,
        "locked_test_predicted": False,
        "configuration": vars(args),
        "metrics": metrics,
        "classification_report": report,
        "training_metrics": train_result.metrics,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda_available": torch.cuda.is_available(),
            "torch_threads": torch.get_num_threads(),
        },
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "metrics": metrics, "locked_test_opened": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
