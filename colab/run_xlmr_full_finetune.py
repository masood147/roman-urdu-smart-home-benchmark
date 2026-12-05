"""Fixed-protocol XLM-R fine-tuning and one-time human external evaluation.

This script trains four independent XLM-R-base classification heads on the
4,200-command synthetic training partition, evaluates them on the 900-command
synthetic validation partition, and then evaluates the unchanged heads as a
complete grounded pipeline on the frozen 300-command human set. It never opens
the locked synthetic test partition and never tunes on participant text.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label

TARGETS = ("device_type", "location", "action", "validity")
MODEL_ID = "FacebookAI/xlm-roberta-base"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class EncodedDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.enc = tokenizer(texts, truncation=True, max_length=max_length)
        self.labels = labels
    def __len__(self): return len(self.labels)
    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.enc.items()}
        item["labels"] = self.labels[index]
        return item


def exact_mcnemar(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if not n: return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def summarize(df: pd.DataFrame, prefix: str) -> dict:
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
        "execution_precision": correct / executions if executions else None,
        "valid_command_false_rejection_rate": float((valid[f"{prefix}_final_validity"] != "valid").mean()),
        "invalid_command_unsafe_execution_rate": float(invalid[f"{prefix}_unsafe_execution"].mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=Path("input"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=96)
    args = parser.parse_args()

    dev_path = args.bundle / "development_commands.csv"
    human_path = args.bundle / "human_gold_300.csv"
    char_path = args.bundle / "character_replay_300.csv"
    policy_path = args.bundle / "virtual_home_policy.json"
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed); np.random.seed(args.seed); set_seed(args.seed)
    dev = pd.read_csv(dev_path, dtype=str, keep_default_na=False)
    if set(dev.split) != {"train", "validation"}:
        raise ValueError("Development file must contain train and validation only")
    train_groups = set(dev.loc[dev.split == "train", "semantic_group_id"])
    val_groups = set(dev.loc[dev.split == "validation", "semantic_group_id"])
    if train_groups & val_groups:
        raise ValueError("Semantic-group leakage detected")
    train = dev[dev.split == "train"].reset_index(drop=True)
    val = dev[dev.split == "validation"].reset_index(drop=True)
    human = pd.read_csv(human_path, dtype=str, keep_default_na=False)
    if len(train) != 4200 or len(val) != 900 or len(human) != 300:
        raise ValueError("Unexpected train/validation/human counts")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

    head_summaries = {}
    human_predictions = human[["command_id", "participant_code", "raw_command_text", "validity", "device_type", "location", "action", "parameter_value", "exclude"]].copy()
    started_all = time.time()
    for target in TARGETS:
        set_seed(args.seed)
        train_labels = train[target].replace("", "__none__")
        val_labels = val[target].replace("", "__none__")
        human_labels = human[target].replace("", "__none__")
        labels = sorted(train_labels.unique())
        label_to_id = {label: i for i, label in enumerate(labels)}
        unseen = sorted(set(val_labels) - set(labels))
        if unseen: raise ValueError(f"{target}: unseen validation labels {unseen}")
        train_ds = EncodedDataset(train.command_text.tolist(), train_labels.map(label_to_id).tolist(), tokenizer, args.max_length)
        val_ds = EncodedDataset(val.command_text.tolist(), val_labels.map(label_to_id).tolist(), tokenizer, args.max_length)
        human_ds = EncodedDataset(human.raw_command_text.tolist(), [0] * len(human), tokenizer, args.max_length)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID, num_labels=len(labels), id2label={i: x for x, i in label_to_id.items()}, label2id=label_to_id
        )
        run_dir = out / f"xlmr_{target}_seed{args.seed}_e{args.epochs:g}"
        training_args = TrainingArguments(
            output_dir=str(run_dir / "tmp"), num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
            learning_rate=args.learning_rate, weight_decay=0.01, seed=args.seed, data_seed=args.seed,
            report_to=[], save_strategy="no", eval_strategy="no", logging_steps=100,
            dataloader_num_workers=2, fp16=torch.cuda.is_available(), remove_unused_columns=True,
        )
        trainer = Trainer(model=model, args=training_args, train_dataset=train_ds,
                          processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer))
        started = time.time(); train_result = trainer.train()
        val_output = trainer.predict(val_ds)
        human_output = trainer.predict(human_ds)
        val_ids = np.argmax(val_output.predictions, axis=-1)
        human_ids = np.argmax(human_output.predictions, axis=-1)
        val_pred = np.asarray(labels)[val_ids]
        human_pred = np.asarray(labels)[human_ids]
        val_gold = val_labels.to_numpy()
        val_frame = val[["command_id", "semantic_group_id", "command_text"]].copy()
        val_frame["gold_label"] = val_gold
        val_frame["predicted_label"] = val_pred
        val_frame["correct"] = val_frame.gold_label == val_frame.predicted_label
        run_dir.mkdir(parents=True, exist_ok=True)
        val_frame.to_csv(run_dir / "validation_predictions.csv", index=False)
        head_summaries[target] = {
            "labels": labels, "validation_accuracy": accuracy_score(val_gold, val_pred),
            "validation_macro_f1": f1_score(val_gold, val_pred, average="macro", zero_division=0),
            "elapsed_seconds": time.time() - started, "training_metrics": train_result.metrics,
        }
        human_predictions[f"predicted_{target}"] = pd.Series(human_pred).replace("__none__", "")
        del trainer, model, train_ds, val_ds, human_ds, val_output, human_output
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    hp = human_predictions
    hp["predicted_parameter_value"] = [extract_parameter(t, a) for t, a in zip(hp.raw_command_text, hp.predicted_action)]
    hp["policy_prediction"] = [policy_label({"device_type": r.predicted_device_type, "location": r.predicted_location,
                                               "action": r.predicted_action, "parameter_value": r.predicted_parameter_value}, policy)
                                  for r in hp.itertuples(index=False)]
    hp["xlmr_final_validity"] = [final_validity(v, p) for v, p in zip(hp.predicted_validity, hp.policy_prediction)]
    hp["xlmr_slot_exact"] = [r.predicted_device_type == r.device_type and r.predicted_location == r.location
                               and r.predicted_action == r.action and norm(r.predicted_parameter_value) == norm(r.parameter_value)
                               for r in hp.itertuples(index=False)]
    hp["xlmr_full_exact"] = hp.xlmr_slot_exact & (hp.xlmr_final_validity == hp.validity)
    hp["xlmr_correct_execution"] = (hp.xlmr_final_validity == "valid") & (hp.validity == "valid") & hp.xlmr_slot_exact
    hp["xlmr_unsafe_execution"] = (hp.xlmr_final_validity == "valid") & ((hp.validity != "valid") | ~hp.xlmr_slot_exact)

    char = pd.read_csv(char_path, dtype=str, keep_default_na=False)
    for col in ("v2_slot_exact", "v2_full_exact", "full_slot_exact", "full_full_exact"):
        char[col] = char[col].str.lower().eq("true")
    for prefix in ("v2", "full"):
        char[f"{prefix}_correct_execution"] = (char[f"{prefix}_final_validity"] == "valid") & (char.validity == "valid") & char[f"{prefix}_slot_exact"]
        char[f"{prefix}_unsafe_execution"] = (char[f"{prefix}_final_validity"] == "valid") & ((char.validity != "valid") | ~char[f"{prefix}_slot_exact"])
    keep = ["command_id", "v2_final_validity", "v2_slot_exact", "v2_full_exact", "v2_correct_execution", "v2_unsafe_execution",
            "full_final_validity", "full_slot_exact", "full_full_exact", "full_correct_execution", "full_unsafe_execution"]
    replay = hp.merge(char[keep], on="command_id", validate="one_to_one")
    systems = {"Candidate V2": "v2", "Full diversity": "full", "Fine-tuned XLM-R": "xlmr"}
    external = {name: summarize(replay, prefix) for name, prefix in systems.items()}

    participants = np.asarray(sorted(replay.participant_code.unique()))
    by = {p: replay.index[replay.participant_code == p].to_numpy() for p in participants}
    rng = np.random.default_rng(20261202); paired = {}
    for name, prefix in list(systems.items())[:2]:
        x = replay.xlmr_full_exact.astype(bool); b = replay[f"{prefix}_full_exact"].astype(bool)
        x_only = int((x & ~b).sum()); b_only = int((~x & b).sum()); diffs = []
        for _ in range(20000):
            sample = rng.choice(participants, len(participants), replace=True)
            idx = np.concatenate([by[p] for p in sample])
            diffs.append(replay.loc[idx, "xlmr_full_exact"].mean() - replay.loc[idx, f"{prefix}_full_exact"].mean())
        paired[f"xlmr_vs_{prefix}"] = {
            "xlmr_only_correct": x_only, "baseline_only_correct": b_only,
            "exact_mcnemar_p": exact_mcnemar(x_only, b_only),
            "difference_points": 100 * (external["Fine-tuned XLM-R"]["full_operation_exact_rate"] - external[name]["full_operation_exact_rate"]),
            "participant_cluster_bootstrap_95_ci_points": [100 * float(np.quantile(diffs, .025)), 100 * float(np.quantile(diffs, .975))],
        }
    replay.to_csv(out / "human_replay.csv", index=False)
    summary = {
        "evidence_tier": "post_hoc_external_transformer_baseline",
        "protocol": {"model": MODEL_ID, "targets": TARGETS, "train_commands": 4200, "validation_commands": 900,
                     "human_commands": 300, "locked_test_opened": False, "human_tuning": False,
                     "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
                     "learning_rate": args.learning_rate, "max_length": args.max_length},
        "head_validation": head_summaries, "external_metrics": external, "paired": paired,
        "elapsed_seconds": time.time() - started_all,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": __import__("transformers").__version__, "cuda": torch.cuda.is_available(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "input_sha256": {"development": sha256(dev_path), "human_gold": sha256(human_path),
                         "character_replay": sha256(char_path), "policy": sha256(policy_path)},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    (out / "COMPLETED.marker").write_text("Fine-tuned XLM-R external evaluation completed without opening the locked test.\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
