"""Benchmark the five-head character-SVM plus deterministic policy architecture."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import random
import statistics
import time
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
MODEL_DIR = ROOT / "results/phase2/validation_robustness_v1_grounded_char_svm"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_grounded_hybrid_efficiency"
TARGETS = ("device_type", "location", "action", "parameter_value", "validity")
WARMUP_BATCHES = 5
BATCH_REPETITIONS = 30
SINGLE_PASSES = 5
POLICY_REPETITIONS = 200


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(value):
    raw = str(value).strip().casefold()
    try: return int(raw)
    except ValueError: return raw
def percentile(values, p):
    ordered = sorted(values); position = (len(ordered) - 1) * p; lo = int(position); hi = min(len(ordered) - 1, lo + 1)
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)
def distribution(values):
    return {"mean_ms": statistics.mean(values), "median_ms": statistics.median(values),
            "p95_ms": percentile(values, 0.95), "min_ms": min(values), "max_ms": max(values),
            "throughput_commands_per_second_from_mean": 1000 / statistics.mean(values)}
def apply_policy(prediction, policy):
    if prediction["validity"] in {"ambiguous", "malformed"}: return prediction["validity"]
    device, location, action = (prediction[k] for k in ("device_type", "location", "action"))
    if not device or not location or not action: return "ambiguous"
    if location not in policy["device_locations"].get(device, []): return "unavailable_device"
    if action not in policy["capabilities"].get(device, {}): return "unsupported_action"
    specification = policy["capabilities"][device][action]
    if specification is not None and norm(prediction["parameter_value"]) not in specification["values"]: return "invalid_parameter"
    return "valid"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle: texts = [r["command_text"] for r in csv.DictReader(handle)]
    paths = {target: MODEL_DIR / f"{target}.joblib" for target in TARGETS}
    models = {target: joblib.load(path) for target, path in paths.items()}
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    for _ in range(WARMUP_BATCHES):
        for target in TARGETS: models[target].predict(texts)
    batch_latencies = []
    for _ in range(BATCH_REPETITIONS):
        started = time.perf_counter_ns()
        batch_predictions = {target: models[target].predict(texts) for target in TARGETS}
        for i in range(len(texts)): apply_policy({target: batch_predictions[target][i] for target in TARGETS}, policy)
        batch_latencies.append((time.perf_counter_ns() - started) / 1_000_000)
    order = list(range(len(texts))); random.Random(20261127).shuffle(order); single_latencies = []
    for _ in range(SINGLE_PASSES):
        for index in order:
            started = time.perf_counter_ns()
            prediction = {target: models[target].predict([texts[index]])[0] for target in TARGETS}
            apply_policy(prediction, policy)
            single_latencies.append((time.perf_counter_ns() - started) / 1_000_000)
    predictions = [{target: models[target].predict(texts)[i] for target in TARGETS} for i in range(len(texts))]
    policy_latencies = []
    for _ in range(POLICY_REPETITIONS):
        for prediction in predictions:
            started = time.perf_counter_ns(); apply_policy(prediction, policy)
            policy_latencies.append((time.perf_counter_ns() - started) / 1_000_000)
    footprint = sum(path.stat().st_size for path in paths.values())
    report = {
        "scope": "warm-cache CPU benchmark of five-head character-SVM plus deterministic policy",
        "environment": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()},
        "commands": len(texts), "warmup_batches": WARMUP_BATCHES, "batch_repetitions": BATCH_REPETITIONS,
        "single_command_measurements": len(single_latencies), "policy_measurements": len(policy_latencies),
        "combined_artifact_bytes": footprint, "combined_artifact_mib": footprint / (1024 ** 2),
        "single_command_end_to_end_latency": distribution(single_latencies),
        "batch_end_to_end_latency": distribution(batch_latencies),
        "batch_amortized_per_command_latency": distribution([x / len(texts) for x in batch_latencies]),
        "policy_only_latency": distribution(policy_latencies),
        "measurement_guardrails": ["Warm-cache local CPU measurements are hardware-specific.",
                                   "Batch amortized and single-command request latencies must be reported separately.",
                                   "No process-memory claim is made; serialized artifact footprint is reported."],
        "model_hashes": {path.name: digest(path) for path in paths.values()}, "policy_sha256": digest(POLICY),
    }
    report_path = OUTPUT / "efficiency.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "efficiency_summary.csv"
    rows = [
        {"measurement": "single_command_end_to_end", **report["single_command_end_to_end_latency"]},
        {"measurement": "batch_total_450", **report["batch_end_to_end_latency"]},
        {"measurement": "batch_amortized_per_command", **report["batch_amortized_per_command_latency"]},
        {"measurement": "policy_only", **report["policy_only_latency"]},
    ]
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    manifest = {"diagnostic_sha256": digest(DATA), "report_sha256": digest(report_path),
                "table_sha256": digest(table_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"artifact_mib": report["combined_artifact_mib"], "single": report["single_command_end_to_end_latency"],
                      "batch_amortized": report["batch_amortized_per_command_latency"], "policy": report["policy_only_latency"]}, indent=2))


if __name__ == "__main__": main()
