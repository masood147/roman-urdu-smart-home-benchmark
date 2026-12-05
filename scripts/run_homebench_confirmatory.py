"""Run and verify the frozen four-condition Roman Urdu experiment."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

from analyze_homebench_decisions import replay, summary
from freeze_homebench_confirmatory import OUTPUT as FREEZE, SOURCE
from run_homebench_development import (
    DATA, DEMO_IDS, INFERENCE, MODELS, RESULTS, ROOT, SERVER, call_constrained,
    digest, load_policy, response_format, system_prompt,
)
from run_homebench_normalization import normalize
from src.homebench_prompt import installed_devices

OUTPUT = RESULTS.with_name("confirmatory_factorial_v1")
REPLICATION = RESULTS.with_name("confirmatory_factorial_llama3b_v1")
LLAMA3B_SHA256 = "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff"
VARIANTS = ("raw_text", "normalized_text")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")


def load_frozen():
    manifest = read_json(FREEZE / "freeze_manifest.json")
    protocol_path = FREEZE / "protocol.json"
    verify_digest(protocol_path, manifest["protocol_sha256"])
    verify_digest(SOURCE, manifest["source_sha256"])
    test = FREEZE / "test_commands.csv"
    verify_digest(test, manifest["test_sha256"])
    protocol = read_json(protocol_path)
    for path, expected in protocol["code_sha256"].items():
        verify_digest(ROOT / path, expected)
    verify_digest(SERVER, protocol["server_sha256"])
    settings = protocol["settings"]
    policy = load_policy()
    model = protocol["model"]
    weights = ROOT / "models/llm" / MODELS[model]
    verify_digest(weights, settings["weights_sha256"])
    verify_digest(DATA, settings["data_sha256"])
    if (settings["response_format"] != response_format() or settings["inference"] != INFERENCE
            or settings["system_prompt"] != system_prompt(policy) or settings["demonstration_ids"] != DEMO_IDS):
        raise ValueError("Runtime settings differ from the frozen protocol")
    development = {row["command_id"]: row for row in read_csv(DATA)}
    prefix = [{"role": "system", "content": settings["system_prompt"]}]
    for key in DEMO_IDS:
        demo = development[key]
        prefix.extend(({"role": "user", "content": demo["command_text"]},
                       {"role": "assistant", "content": '{"operations":' + demo["gold_operations"] + "}"}))
    rows = read_csv(test)
    strata = Counter(f'{row["category"]}_{row["normalization_applicability"]}' for row in rows)
    if len({row["semantic_group_id"] for row in rows}) != manifest["independent_scenarios"] or strata != manifest["strata"]:
        raise ValueError("Unexpected test membership or category counts")
    schedule = []
    for index, row in enumerate(rows):
        text, transformations = normalize(row["command_text"])
        if text != row["normalized_text"] or transformations != json.loads(row["transformations"]):
            raise ValueError(f"Unexpected normalization: {row['command_id']}")
        if text == row["command_text"]:
            schedule.append((row["command_id"], "identical", text))
        else:
            inputs = [(row["command_id"], key, row[col]) for key, col in (
                ("raw_text", "command_text"), ("normalized_text", "normalized_text"))]
            schedule.extend(inputs if index % 2 == 0 else reversed(inputs))
    if len(schedule) != protocol["inference_budget"]:
        raise ValueError("Unexpected model call count")
    return protocol, model, weights, policy, prefix, rows, schedule


def infer(protocol, model, weights, prefix, schedule, predictions):
    completed = []
    if predictions.exists():
        completed = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
    if [(row["command_id"], row["variant"]) for row in completed] != [
        item[:2] for item in schedule[:len(completed)]
    ]:
        raise ValueError("Saved predictions do not match the frozen schedule prefix")
    if len(completed) == len(schedule):
        return completed
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    config = protocol["server_settings"]
    with (predictions.parent / "server.log").open("ab") as log:
        server = subprocess.Popen(
            [str(SERVER), "-m", str(weights), "--host", "127.0.0.1", "--port", str(port),
             "-c", str(config["context"]), "-np", str(config["slots"]),
             "-t", str(config["cpu_threads"]), "--no-ui"],
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("Local model exited")
                try:
                    with urlopen(endpoint + "/health", timeout=2):
                        break
                except URLError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Local model did not become ready")
            with predictions.open("a", encoding="utf-8") as handle:
                for command_id, variant, text in schedule[len(completed):]:
                    response, latency, finish = call_constrained(
                        endpoint, model, prefix + [{"role": "user", "content": text}])
                    row = {"command_id": command_id, "variant": variant, "raw_response": response,
                           "latency_ms": latency, "finish_reason": finish}
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    completed.append(row)
                    if len(completed) % 15 == 0:
                        print(f"Saved {len(completed)}/{len(schedule)} model responses.", flush=True)
        finally:
            server.terminate()
            server.wait(timeout=15)
    return completed


def paired_interval(rows, left, right):
    strata = defaultdict(list)
    for row in rows:
        def success(condition):
            variant, decision = condition
            return int(row[variant][decision]["command_success"])

        strata[row["category"], row["normalization_applicability"]].append(success(left) - success(right))
    rnd = random.Random(2026)
    samples = sorted(100 * sum(sum(rnd.choices(group, k=len(group))) for group in strata.values()) / len(rows)
                     for _ in range(10000))
    return {"percentage_point_difference": 100 * sum(map(sum, strata.values())) / len(rows),
            "bootstrap_95_percent_interval": [samples[249], samples[9749]]}


def score(rows, predictions, policy):
    responses = {(r["command_id"], r["variant"]): r for r in predictions}
    devices = {item["device_id"]: item["device_type"] for item in installed_devices(policy)}
    outcomes = []
    for row in rows:
        ident = row["command_id"]
        gold = json.loads(row["gold_operations"])
        result = {key: row[key] for key in ("command_id", "category", "normalization_applicability")}
        for variant in VARIANTS:
            prediction = responses.get((ident, "identical")) or responses[ident, variant]
            result[variant] = replay(dict(prediction, category=row["category"]), gold, policy, devices)
        outcomes.append(result)
    breakdown = {"overall": outcomes}
    for field in ("category", "normalization_applicability"):
        for label in sorted({row[field] for row in outcomes}):
            breakdown[f"{field}_{label}"] = [row for row in outcomes if row[field] == label]
    metrics = {key: {variant: summary([row[variant] for row in group]) for variant in VARIANTS}
               for key, group in breakdown.items()}
    comparisons = {
        "normalization_with_model_decisions": (("normalized_text", "raw"), ("raw_text", "raw")),
        "normalization_with_policy_decisions": (("normalized_text", "policy"), ("raw_text", "policy")),
        "policy_on_raw_text": (("raw_text", "policy"), ("raw_text", "raw")),
        "policy_on_normalized_text": (("normalized_text", "policy"), ("normalized_text", "raw")),
        "combined_vs_raw_model": (("normalized_text", "policy"), ("raw_text", "raw")),
    }
    return outcomes, metrics, {key: paired_interval(outcomes, *pair) for key, pair in comparisons.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama3b-weights", type=Path, help="Run the frozen model-family replication.")
    args = parser.parse_args()
    protocol, model, weights, policy, prefix, rows, schedule = load_frozen()
    destination = OUTPUT
    original_protocol = FREEZE / "protocol.json"
    run_protocol = original_protocol
    if args.llama3b_weights:
        destination = REPLICATION
        weights = args.llama3b_weights.resolve(strict=True)
        verify_digest(weights, LLAMA3B_SHA256)
        model = "llama3b"
        destination.mkdir(parents=True, exist_ok=True)
        run_protocol = destination / "replication_protocol.json"
        extension = {
            "base_protocol_sha256": digest(original_protocol),
            "test_sha256": digest(FREEZE / "test_commands.csv"),
            "model": "Llama 3.2 3B Instruct Q4_K_M",
            "runtime_model_id": model,
            "weights_sha256": LLAMA3B_SHA256,
            "weights_source": "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            "conditions": protocol["conditions"],
            "unchanged_settings": ["dataset", "schedule", "prompt", "demonstrations", "response_schema",
                                   "inference_parameters", "server_settings", "normalizer", "decision_policy",
                                   "evaluator", "paired_bootstrap"],
        }
        if run_protocol.exists():
            if read_json(run_protocol) != extension:
                raise ValueError("Replication protocol changed")
        else:
            with run_protocol.open("x", encoding="utf-8") as handle:
                json.dump(extension, handle, indent=2)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "summary.json"
    if output.exists():
        raise FileExistsError("Confirmatory evaluation is already complete")
    predictions = destination / "predictions.jsonl"
    lock = destination / "running.lock"
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        completed = infer(protocol, model, weights, prefix, schedule, predictions)
        outcomes, metrics, comparisons = score(rows, completed, policy)
        replay_file = destination / "replay.json"
        replay_file.write_text(json.dumps(outcomes, indent=2) + "\n", encoding="utf-8")
        report = {"scenario_count": len(rows), "model_calls": len(completed), "model": model,
                  "weights_sha256": digest(weights), "protocol_sha256": digest(run_protocol),
                  "base_protocol_sha256": digest(original_protocol),
                  "test_sha256": digest(FREEZE / "test_commands.csv"),
                  "predictions_sha256": digest(predictions), "replay_sha256": digest(replay_file),
                  "metrics": metrics, "paired_bootstrap_comparisons": comparisons}
        pending = output.with_suffix(".tmp")
        pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pending.rename(output)
        for variant, cells in metrics["overall"].items():
            for decision in ("raw", "policy"):
                print(variant, decision, {key: cells[decision][key] for key in
                      ("command_successes", "operation_f1", "exact_rejected_operations",
                       "commands_with_unexpected_execution")})
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
