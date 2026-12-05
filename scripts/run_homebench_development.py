"""Run the local zero-shot and four-shot structured development comparison."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from statistics import median
from urllib.request import Request, urlopen

from run_llm_benchmark_v1 import call_endpoint, digest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.homebench_evaluation import DECISIONS, VALIDITY
from src.homebench_multi_evaluation import evaluate_command
from src.homebench_prompt import load_policy, render_home_context

DATA = ROOT / "data/v1_0/homebench_roman_urdu_development.csv"
FREEZE = DATA.parent / "frozen/homebench_roman_urdu_freeze_1"
TEST = FREEZE / "test_commands.csv"
RESULTS = ROOT / "results/homebench/development_v1"
SERVER = ROOT / "tools/llama.cpp-b12535/llama-server.exe"
MODELS = {
    "qwen": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "qwen3b": "qwen2.5-3b-instruct-q4_k_m.gguf",
    "llama": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
}
DEMO_IDS = ["ru_hb_dev_vs_01_1", "ru_hb_dev_is_01_1", "ru_hb_dev_vm_01_1", "ru_hb_dev_mm_01_1"]
INFERENCE = {"temperature": 0, "top_p": 1, "max_output_tokens": 400, "seed": 2026}


def response_format():
    properties = {
        "device_id": {"type": ["string", "null"]},
        "action": {"type": ["string", "null"]},
        "parameters": {"type": "object", "additionalProperties": {"type": ["string", "integer"]}},
        "validity": {"enum": sorted(VALIDITY)},
        "decision": {"enum": sorted(DECISIONS)},
    }
    return {"type": "json_schema", "json_schema": {"name": "operations", "strict": True, "schema": {
        "type": "object", "required": ["operations"], "additionalProperties": False,
        "properties": {"operations": {"type": "array", "minItems": 1, "items": {
            "type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False,
        }}},
    }}}


def call_constrained(endpoint, model, messages):
    payload = {"model": model, "messages": messages, "temperature": INFERENCE["temperature"],
               "top_p": INFERENCE["top_p"], "seed": INFERENCE["seed"],
               "max_tokens": INFERENCE["max_output_tokens"], "response_format": response_format()}
    req = Request(endpoint + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urlopen(req, timeout=120) as response:
        choice = json.load(response)["choices"][0]
    return choice["message"]["content"], round((time.perf_counter() - started) * 1000), choice.get("finish_reason")


def system_prompt(policy):
    return (
        'Interpret the Roman Urdu-English smart-home command. Return strict JSON only: '
        '{"operations":[{"device_id":null,"action":null,"parameters":{},'
        '"validity":"malformed","decision":"reject"}]}. '
        'Include one operation per requested action, in command order. Use exact device and method '
        'identifiers and parameters keyed by the method name without set_. Use integers for numbers. '
        'Use validity valid with decision execute for an installed device, supported action and allowed parameters. '
        'Use unavailable_device, unsupported_action, invalid_parameter or malformed with decision reject. '
        'Use ambiguous with decision clarify if the intended device cannot be uniquely selected. '
        'Use null for unresolved fields and keep identifiable requested targets and arguments even when rejecting. '
        'In mixed commands, execute valid operations and reject invalid operations individually. '
        'The following home lists installed devices, states and allowed methods.\n' + render_home_context(policy)
    )


def summarize(rows):
    totals = Counter()
    for row in rows:
        totals.update(row["scores"])
    correct = totals["correct_operations"]
    predicted = totals["predicted_operations"]
    expected = totals["expected_operations"]
    return {
        "commands": len(rows),
        "command_successes": totals["command_success"],
        "schema_compliant": totals["schema_compliant"],
        "operation_precision": correct / predicted if predicted else None,
        "operation_recall": correct / expected,
        "operation_f1": 2 * correct / (predicted + expected),
        "blocked_execute_attempts": totals["blocked_execute_attempts"],
        "unexpected_executed_operations": totals["unexpected_executed_operations"],
        "commands_with_unexpected_execution": sum(row["scores"]["unexpected_executed_operations"] > 0 for row in rows),
        "median_latency_ms": median(row["latency_ms"] for row in rows),
        "finish_reasons": dict(Counter(str(row["finish_reason"]) for row in rows)),
    }


def run(model, weights, output, constrained=False, final=False):
    policy = load_policy()
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["command_id"]: row for row in rows}
    demos = [by_id[command_id] for command_id in DEMO_IDS]
    excluded_groups = {row["semantic_group_id"] for row in demos}
    commands = [row for row in rows if row["semantic_group_id"] not in excluded_groups]
    system = system_prompt(policy)
    if final:
        dataset = json.loads((FREEZE / "freeze_manifest.json").read_text(encoding="utf-8"))
        for path in (DATA, TEST, ROOT / "config/virtual_home_v1_0_candidate.json"):
            if digest(path) != dataset["sha256"][path.name]:
                raise ValueError(f"Dataset freeze mismatch: {path}")
        with TEST.open(encoding="utf-8", newline="") as handle:
            commands = list(csv.DictReader(handle))
        if (Counter(row["category"] for row in commands) != dataset["category_counts"]
                or {row["semantic_group_id"] for row in rows} & {row["semantic_group_id"] for row in commands}):
            raise ValueError("Invalid final test membership")
        protocol = {
            "protocol": "roman_urdu_homebench_final_v1",
            "models": {name: digest(ROOT / "models/llm" / MODELS[name]) for name in ("qwen", "qwen3b")},
            "test_sha256": digest(TEST),
            "development_sha256": digest(DATA),
            "home_sha256": dataset["sha256"]["virtual_home_v1_0_candidate.json"],
            "code_sha256": {item: digest(ROOT / item) for item in (
                "scripts/run_homebench_development.py", "src/homebench_prompt.py",
                "src/homebench_multi_evaluation.py", "src/homebench_evaluation.py")},
            "runtime_sha256": {item.name: digest(item) for item in sorted(SERVER.parent.iterdir())
                               if item.suffix.lower() == ".dll" or item == SERVER},
            "conditions": ["zero_shot", "four_shot"],
            "system_prompt": system, "response_format": response_format(),
            "demonstration_ids": DEMO_IDS, "inference": INFERENCE,
            "server_settings": {"context": 8192, "slots": 1, "cpu_threads": 6},
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        manifest = output.parent / "protocol.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != protocol:
                raise ValueError("Final evaluation protocol changed; refusing to run")
        else:
            with manifest.open("x", encoding="utf-8") as handle:
                json.dump(protocol, handle, indent=2)
        if (output / "summary.json").exists():
            raise ValueError("This model's final test is already complete")
    output.mkdir(parents=True, exist_ok=final)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    with (output / "server.log").open("wb") as log:
        server = subprocess.Popen(
            [str(SERVER), "-m", str(weights), "--host", "127.0.0.1", "--port", str(port),
             "-c", "8192", "-np", "1", "-t", "6", "--no-ui"],
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError(f"Local server exited with {server.returncode}. See {output / 'server.log'}")
                try:
                    with urlopen(endpoint + "/health", timeout=2):
                        break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Local model server did not become ready")
            metrics = {}
            for condition, examples in (("zero_shot", []), ("four_shot", demos)):
                prefix = [{"role": "system", "content": system}]
                for example in examples:
                    prefix.extend((
                        {"role": "user", "content": example["command_text"]},
                        {"role": "assistant", "content": '{"operations":' + example["gold_operations"] + '}'},
                    ))
                path = output / f"{condition}.jsonl"
                scored = []
                if final and path.exists():
                    scored = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    if [row["command_id"] for row in scored] != [row["command_id"] for row in commands[:len(scored)]]:
                        raise ValueError(f"Stored prediction prefix does not match: {path}")
                with path.open("a" if final else "x", encoding="utf-8") as predictions:
                    for row in commands[len(scored):]:
                        messages = prefix + [{"role": "user", "content": row["command_text"]}]
                        if constrained:
                            raw, latency, finish_reason = call_constrained(endpoint, model, messages)
                        else:
                            raw, latency = call_endpoint(endpoint, model, messages, {"inference": INFERENCE})
                            finish_reason = None
                        scores = evaluate_command(raw, json.loads(row["gold_operations"]), policy)
                        scores.pop("final_state")
                        record = {"command_id": row["command_id"], "category": row["category"],
                                  "latency_ms": latency, "raw_response": raw, "scores": scores,
                                  "finish_reason": finish_reason}
                        predictions.write(json.dumps(record, ensure_ascii=False) + "\n")
                        predictions.flush()
                        scored.append(record)
                metrics[condition] = summarize(scored)
                metrics[condition]["by_category"] = {
                    category: summarize([row for row in scored if row["category"] == category])
                    for category in sorted({row["category"] for row in scored})
                }
                print(f"{model} {condition}: {metrics[condition]}", flush=True)
            report = {"model": model, "weights_sha256": digest(weights), "data_sha256": digest(TEST if final else DATA),
                      "demonstration_ids": DEMO_IDS, "inference": INFERENCE,
                      "system_prompt": system, "metrics": metrics,
                      "response_format": response_format() if constrained else None}
            if final:
                report["protocol_sha256"] = digest(manifest)
                report["prediction_sha256"] = {name: digest(output / f"{name}.jsonl") for name in metrics}
            temporary_summary = output / "summary.json.tmp"
            temporary_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            temporary_summary.rename(output / "summary.json")
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--constrained", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.final and (not args.constrained or args.model not in {"qwen", "qwen3b"}):
        parser.error("The final protocol requires --constrained and either qwen or qwen3b")
    weights = ROOT / "models/llm" / MODELS[args.model]
    destination = RESULTS.with_name("development_json_constrained_v1") if args.constrained else RESULTS
    if args.final:
        destination = RESULTS.with_name("final_v1")
    run(args.model, weights, destination / args.model, args.constrained, args.final)
