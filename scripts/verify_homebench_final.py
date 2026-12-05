"""Verify the final run and report paired semantic-group uncertainty."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.homebench_multi_evaluation import evaluate_command
from src.homebench_prompt import load_policy
from run_homebench_development import summarize

RESULTS = ROOT / "results/homebench/final_v1"
TEST = ROOT / "data/v1_0/frozen/homebench_roman_urdu_freeze_1/test_commands.csv"
MODELS = ("qwen", "qwen3b")
CONDITIONS = ("zero_shot", "four_shot")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_interval(left, right, gold):
    groups = defaultdict(list)
    for a, b, reference in zip(left, right, gold, strict=True):
        groups[reference["semantic_group_id"]].append(
            int(a["scores"]["command_success"]) - int(b["scores"]["command_success"])
        )
    by_category = defaultdict(list)
    for row in gold:
        group = row["semantic_group_id"]
        if group in groups:
            differences = groups.pop(group)
            if len(differences) != 2:
                raise ValueError(f"Expected two wordings in {group}")
            by_category[row["category"]].append(sum(differences) / len(differences))
    group_count = sum(map(len, by_category.values()))
    generator = random.Random(2026)
    samples = sorted(
        sum(sum(generator.choices(values, k=len(values))) for values in by_category.values()) / group_count
        for _ in range(10000)
    )
    return {"difference_percentage_points": 100 * sum(map(sum, by_category.values())) / group_count,
            "bootstrap_95_percent_interval": [samples[249] * 100, samples[9749] * 100]}


def verify(destination):
    protocol = destination / "protocol.json"
    assert digest(TEST) == read_json(protocol)["test_sha256"]
    with TEST.open(encoding="utf-8", newline="") as handle:
        gold = list(csv.DictReader(handle))
    runs = {}
    metrics = {}
    policy = load_policy()
    for model in MODELS:
        folder = destination / model
        summary = read_json(folder / "summary.json")
        assert summary["protocol_sha256"] == digest(protocol)
        metrics[model] = summary["metrics"]
        for condition in CONDITIONS:
            path = folder / f"{condition}.jsonl"
            assert digest(path) == summary["prediction_sha256"][condition]
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert [(row["command_id"], row["category"]) for row in records] == [
                (row["command_id"], row["category"]) for row in gold
            ]
            for row, reference in zip(records, gold, strict=True):
                replay = evaluate_command(row["raw_response"], json.loads(reference["gold_operations"]), policy)
                replay.pop("final_state")
                assert replay == row["scores"], row["command_id"]
            reported = metrics[model][condition]
            assert all(reported[key] == value for key, value in summarize(records).items())
            for category, category_metrics in reported["by_category"].items():
                assert category_metrics == summarize([row for row in records if row["category"] == category])
            runs[model, condition] = records
    comparisons = {
        f"{model}_four_minus_zero": paired_interval(runs[model, "four_shot"], runs[model, "zero_shot"], gold)
        for model in MODELS
    }
    comparisons.update({
        f"qwen3b_minus_qwen_{condition}": paired_interval(runs["qwen3b", condition], runs["qwen", condition], gold)
        for condition in CONDITIONS
    })
    return {"verified_predictions": sum(map(len, runs.values())), "metrics": metrics,
            "paired_command_success_comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify(RESULTS), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(report)
    else:
        print(report, end="")
