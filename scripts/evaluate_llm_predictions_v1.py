"""Evaluate frozen LLM prediction artifacts without repairing model output."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from sklearn.metrics import accuracy_score, classification_report


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "data" / "v1_0" / "frozen" / "synthetic_v1_0_freeze_2"
CONFIG = ROOT / "config" / "llm_benchmark_v1_0.json"
OUTPUT = ROOT / "results" / "phase2" / "llm_final_comparison"
MODELS = {
    "qwen2.5-0.5b-instruct-q4-k-m": ROOT / "results" / "phase2" / "llm_qwen2_5_0_5b_predictions.csv",
    "llama-3.2-1b-instruct-q4-k-m": ROOT / "results" / "phase2" / "llm_llama3_2_1b_predictions.csv",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metrics(gold: list[str], predicted: list[str]) -> dict:
    labels = sorted(set(gold))
    report = classification_report(gold, predicted, labels=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": report["macro avg"]["f1-score"],
        "classification_report": report,
    }


def main() -> int:
    gold = read_csv(FREEZE / "development_commands.csv") + read_csv(FREEZE / "held_out_test_commands.csv")
    if len(gold) != 3000 or len({row["command_id"] for row in gold}) != 3000:
        raise ValueError("Gold benchmark count/uniqueness mismatch")
    gold_by_id = {row["command_id"]: row for row in gold}
    summary = {"benchmark_id": json.loads(CONFIG.read_text(encoding="utf-8"))["benchmark_id"], "models": {}}
    for model_id, path in MODELS.items():
        rows = read_csv(path)
        ids = [row["command_id"] for row in rows]
        if len(rows) != 3000 or len(set(ids)) != 3000 or set(ids) != set(gold_by_id):
            raise ValueError(f"Prediction coverage mismatch for {model_id}")
        model_result = {"prediction_sha256": digest(path), "splits": {}}
        for split in ("train", "validation", "test"):
            subset = [row for row in rows if gold_by_id[row["command_id"]]["split"] == split]
            gold_action = [gold_by_id[row["command_id"]]["action"] for row in subset]
            gold_validity = [gold_by_id[row["command_id"]]["validity"] for row in subset]
            predicted_action = [row["predicted_action"] if row["parse_status"] == "ok" else "__invalid_output__" for row in subset]
            predicted_validity = [row["predicted_validity"] if row["parse_status"] == "ok" else "__invalid_output__" for row in subset]
            latencies = [int(row["latency_ms"]) for row in subset]
            parse_ok = sum(row["parse_status"] == "ok" for row in subset)
            model_result["splits"][split] = {
                "commands": len(subset),
                "parse_success_rate": parse_ok / len(subset),
                "invalid_output_rate": 1 - (parse_ok / len(subset)),
                "action": metrics(gold_action, predicted_action),
                "validity": metrics(gold_validity, predicted_validity),
                "joint_exact_match": sum(
                    pa == ga and pv == gv
                    for pa, ga, pv, gv in zip(predicted_action, gold_action, predicted_validity, gold_validity)
                ) / len(subset),
                "latency_ms": {"mean": mean(latencies), "median": median(latencies)},
            }
        summary["models"][model_id] = model_result
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUT / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "config_sha256": digest(CONFIG),
        "metrics_sha256": digest(metrics_path),
        "development_sha256": digest(FREEZE / "development_commands.csv"),
        "test_sha256": digest(FREEZE / "held_out_test_commands.csv"),
        "strict_invalid_outputs_count_as_wrong": True,
        "manual_repairs": 0,
    }
    (OUTPUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Frozen LLM evaluation complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
