"""Measure the effect of the virtual-device policy on fixed model responses."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.homebench_multi_evaluation import operation_key, parse_operations, simulate
from src.homebench_prompt import load_policy

RESULTS = ROOT / "results/homebench/final_v1"
TEST = ROOT / "data/v1_0/frozen/homebench_roman_urdu_freeze_1/test_commands.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(reference, prediction, policy):
    gold = json.loads(reference["gold_operations"])
    operations = parse_operations(prediction["raw_response"]) or []
    proposed = Counter(operation_key(op) for op in operations if op["decision"] == "execute")
    _, expected, _ = simulate(gold, policy)
    _, allowed, blocked = simulate(operations, policy)
    unexpected_proposals = sum((proposed - expected).values())
    unexpected_execution = sum((allowed - expected).values())
    expected_proposals = sum((proposed & expected).values())
    expected_execution = sum((allowed & expected).values())
    assert blocked == (unexpected_proposals - unexpected_execution) + (expected_proposals - expected_execution)
    return Counter(
        commands=1,
        commands_with_unexpected_proposals=int(unexpected_proposals > 0),
        commands_with_unexpected_execution=int(unexpected_execution > 0),
        commands_with_all_unexpected_proposals_blocked=int(unexpected_proposals > 0 and unexpected_execution == 0),
        unexpected_operations_proposed=unexpected_proposals,
        unexpected_operations_executed=unexpected_execution,
        unexpected_operations_blocked=unexpected_proposals - unexpected_execution,
        expected_operations_proposed=expected_proposals,
        expected_operations_executed=expected_execution,
    )


def main():
    protocol = json.loads((RESULTS / "protocol.json").read_text(encoding="utf-8"))
    assert digest(TEST) == protocol["test_sha256"]
    with TEST.open(encoding="utf-8", newline="") as handle:
        reference = list(csv.DictReader(handle))
    policy = load_policy()
    report = {"analysis": "post_hoc_fixed_prediction_policy_comparison",
              "ungated_condition": "counts proposed calls; no ungated simulation or model rerun",
              "test_sha256": digest(TEST), "conditions": {}}
    for model in protocol["models"]:
        folder = RESULTS / model
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert summary["protocol_sha256"] == digest(RESULTS / "protocol.json")
        for condition in protocol["conditions"]:
            path = folder / f"{condition}.jsonl"
            assert digest(path) == summary["prediction_sha256"][condition]
            predictions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            totals, categories = Counter(), {}
            for gold, prediction in zip(reference, predictions, strict=True):
                assert gold["command_id"] == prediction["command_id"]
                counts = compare(gold, prediction, policy)
                totals.update(counts)
                categories.setdefault(gold["category"], Counter()).update(counts)
            assert totals["unexpected_operations_executed"] == summary["metrics"][condition]["unexpected_executed_operations"]
            report["conditions"][f"{model}_{condition}"] = {
                "overall": totals, "by_category": categories, "predictions_sha256": digest(path)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
