"""Benchmark footprint and latency of frozen classifiers and the grounded pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
CLASSICAL_DIR = ROOT / "results/phase2/classical_development_freeze_2"
LLM_RESULT_DIR = ROOT / "results/phase2/validation_robustness_v1_cross_model_zero_shot"
PIPELINE_DIR = ROOT / "results/phase2/validation_robustness_v1_llama3b_fixed"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_efficiency"
REPETITIONS = 30
WARMUPS = 5

MODEL_FILES = {
    "qwen2.5-0.5b": ROOT / "models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "llama3.2-1b": ROOT / "models/llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    "qwen2.5-3b": ROOT / "models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
    "llama3.2-3b": Path.home() / "AppData/Local/RomanUrduHomeBench/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
}
CLASSICAL_FILES = {
    "word_tfidf_logreg": [CLASSICAL_DIR / "word_tfidf_logreg_action.joblib", CLASSICAL_DIR / "word_tfidf_logreg_validity.joblib"],
    "char_tfidf_linear_svm": [CLASSICAL_DIR / "char_tfidf_linear_svm_action.joblib", CLASSICAL_DIR / "char_tfidf_linear_svm_validity.joblib"],
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def distribution(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(values), "median_ms": statistics.median(values),
        "p95_ms": percentile(values, 0.95), "min_ms": min(values), "max_ms": max(values),
        "throughput_commands_per_second_from_mean": 1000 / statistics.mean(values),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        texts = [r["command_text"] for r in csv.DictReader(handle)]
    if len(texts) != 450:
        raise RuntimeError("Expected 450 diagnostic commands")

    classical: dict[str, object] = {}
    for name, files in CLASSICAL_FILES.items():
        action_model, validity_model = (joblib.load(path) for path in files)
        for _ in range(WARMUPS):
            action_model.predict(texts); validity_model.predict(texts)
        batch_ms = []
        for _ in range(REPETITIONS):
            started = time.perf_counter()
            action_model.predict(texts); validity_model.predict(texts)
            batch_ms.append((time.perf_counter() - started) * 1000)
        per_command = [value / len(texts) for value in batch_ms]
        classical[name] = {
            "artifact_bytes": sum(path.stat().st_size for path in files),
            "artifact_mib": sum(path.stat().st_size for path in files) / (1024 ** 2),
            "warmup_batches": WARMUPS, "timed_batches": REPETITIONS, "commands_per_batch": len(texts),
            "batch_latency": distribution(batch_ms), "amortized_per_command_latency": distribution(per_command),
            "artifact_sha256": {path.name: digest(path) for path in files},
        }

    llms: dict[str, object] = {}
    for name, weights in MODEL_FILES.items():
        prediction_path = LLM_RESULT_DIR / name / "predictions.jsonl"
        records = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines()]
        latencies = [float(r["latency_ms"]) for r in records]
        llms[name] = {
            "weights_bytes": weights.stat().st_size, "weights_mib": weights.stat().st_size / (1024 ** 2),
            "requests": len(latencies), "request_latency": distribution(latencies),
            "weights_sha256": digest(weights), "predictions_sha256": digest(prediction_path),
        }

    resolver_path = PIPELINE_DIR / "resolver_predictions.jsonl"
    verifier_path = PIPELINE_DIR / "verifier_predictions.jsonl"
    resolver = {r["command_id"]: r for r in map(json.loads, resolver_path.read_text(encoding="utf-8").splitlines())}
    verifier = {r["command_id"]: r for r in map(json.loads, verifier_path.read_text(encoding="utf-8").splitlines())}
    combined = [float(item["latency_ms"]) + float(verifier.get(command_id, {}).get("latency_ms", 0)) for command_id, item in resolver.items()]
    pipeline = {
        "commands": len(resolver), "verifier_calls": len(verifier),
        "resolver_request_latency": distribution([float(r["latency_ms"]) for r in resolver.values()]),
        "verifier_request_latency": distribution([float(r["latency_ms"]) for r in verifier.values()]),
        "end_to_end_amortized_per_command": distribution(combined),
        "total_observed_inference_seconds": sum(combined) / 1000,
        "resolver_predictions_sha256": digest(resolver_path), "verifier_predictions_sha256": digest(verifier_path),
    }
    report = {
        "scope": "CPU efficiency and footprint on the 450-command validation robustness diagnostic",
        "environment": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()},
        "measurement_notes": [
            "LLM latency is observed end-to-end request latency from sequential llama.cpp runs.",
            "Classical latency is warm-cache batch inference; per-command values are amortized and not single-request latency.",
            "Latency results are system-specific and should not be generalized to other hardware.",
        ],
        "classical_models": classical, "zero_shot_llms": llms, "grounded_llama3b_pipeline": pipeline,
    }
    report_path = OUTPUT / "efficiency.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "efficiency_summary.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["system", "footprint_mib", "mean_latency_ms", "median_latency_ms", "p95_latency_ms", "throughput_commands_per_second"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for name, values in classical.items():
            latency = values["amortized_per_command_latency"]
            writer.writerow({"system": name, "footprint_mib": values["artifact_mib"],
                             "mean_latency_ms": latency["mean_ms"], "median_latency_ms": latency["median_ms"],
                             "p95_latency_ms": latency["p95_ms"], "throughput_commands_per_second": latency["throughput_commands_per_second_from_mean"]})
        for name, values in llms.items():
            latency = values["request_latency"]
            writer.writerow({"system": name, "footprint_mib": values["weights_mib"],
                             "mean_latency_ms": latency["mean_ms"], "median_latency_ms": latency["median_ms"],
                             "p95_latency_ms": latency["p95_ms"], "throughput_commands_per_second": latency["throughput_commands_per_second_from_mean"]})
        latency = pipeline["end_to_end_amortized_per_command"]
        writer.writerow({"system": "grounded_llama3b_pipeline", "footprint_mib": llms["llama3.2-3b"]["weights_mib"],
                         "mean_latency_ms": latency["mean_ms"], "median_latency_ms": latency["median_ms"],
                         "p95_latency_ms": latency["p95_ms"], "throughput_commands_per_second": latency["throughput_commands_per_second_from_mean"]})
    manifest = {"diagnostic_sha256": digest(DATA), "report_sha256": digest(report_path),
                "table_sha256": digest(table_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"classical": {k: v["amortized_per_command_latency"] for k, v in classical.items()},
                      "llms": {k: v["request_latency"] for k, v in llms.items()}, "pipeline": pipeline["end_to_end_amortized_per_command"]}, indent=2))


if __name__ == "__main__":
    main()
