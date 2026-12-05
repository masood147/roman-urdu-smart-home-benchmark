"""Run the frozen zero-shot LLM protocol through an OpenAI-compatible local endpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from urllib import request


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "llm_benchmark_v1_0.json"
FREEZE = ROOT / "data" / "v1_0" / "frozen" / "synthetic_v1_0_freeze_2"
DEVELOPMENT = FREEZE / "development_commands.csv"
TEST = FREEZE / "held_out_test_commands.csv"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def system_prompt(config: dict) -> str:
    actions = ", ".join(repr(value) for value in config["allowed_actions"])
    validity = ", ".join(config["allowed_validity_labels"])
    return (
        "You classify one Roman Urdu-English smart-home command. "
        "Return exactly one JSON object with only two string fields: action and validity. "
        f"action must be one of [{actions}]. validity must be one of [{validity}]. "
        "Use validity=ambiguous when the intended installed device cannot be uniquely selected; "
        "unavailable_device when the requested device is not installed; unsupported_action when the "
        "device cannot perform the requested action; invalid_parameter for an invalid or out-of-range "
        "value; malformed when no complete actionable request exists; otherwise valid. "
        "Do not add explanations or Markdown."
    )


def build_messages(command_text: str, config: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt(config)},
        {"role": "user", "content": command_text},
    ]


def parse_prediction(text: str, config: dict) -> tuple[str, str, str]:
    try:
        value = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return "", "", "invalid_json"
    if not isinstance(value, dict) or set(value) != {"action", "validity"}:
        return "", "", "invalid_schema"
    action, validity = value.get("action"), value.get("validity")
    if action not in config["allowed_actions"] or validity not in config["allowed_validity_labels"]:
        return "", "", "invalid_label"
    return action, validity, "ok"


def call_endpoint(endpoint: str, model: str, messages: list[dict], config: dict) -> tuple[str, int]:
    inference = config["inference"]
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": inference["temperature"],
        "top_p": inference["top_p"],
        "max_tokens": inference["max_output_tokens"],
        "seed": inference["seed"],
        "stream": False,
    }).encode("utf-8")
    started = time.perf_counter()
    req = request.Request(endpoint.rstrip("/") + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=120) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["choices"][0]["message"]["content"], round((time.perf_counter() - started) * 1000)


def load_rows(split_scope: str) -> list[dict]:
    paths = [DEVELOPMENT] if split_scope == "development" else [TEST] if split_scope == "test" else [DEVELOPMENT, TEST]
    rows: list[dict] = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--scope", choices=["development", "test", "all"], default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted append-only run after verifying its command prefix.")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    planned = {item["id"]: item for item in config["planned_local_models"]}
    if args.model_id not in planned:
        raise ValueError("Model is not in the frozen LLM protocol")
    if args.output.exists() and not args.resume:
        raise PermissionError("Output already exists; overwrite/rerun refused")
    rows = load_rows(args.scope)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["command_id", "semantic_group_id", "split", "predicted_action", "predicted_validity", "parse_status", "latency_ms", "raw_response"]
    completed = 0
    if args.resume:
        if not args.output.is_file():
            raise FileNotFoundError("Resume output does not exist")
        with args.output.open(encoding="utf-8", newline="") as existing_handle:
            existing = list(csv.DictReader(existing_handle))
        expected_prefix = [row["command_id"] for row in rows[:len(existing)]]
        if [row["command_id"] for row in existing] != expected_prefix:
            raise PermissionError("Resume refused: existing predictions are not the expected command prefix")
        completed = len(existing)
    mode = "a" if args.resume else "x"
    with args.output.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not args.resume:
            writer.writeheader()
        for row in rows[completed:]:
            raw, latency = call_endpoint(args.endpoint, planned[args.model_id]["runtime_model_name"], build_messages(row["command_text"], config), config)
            action, validity, status = parse_prediction(raw, config)
            writer.writerow({
                "command_id": row["command_id"], "semantic_group_id": row["semantic_group_id"], "split": row["split"],
                "predicted_action": action, "predicted_validity": validity, "parse_status": status,
                "latency_ms": latency, "raw_response": raw,
            })
            handle.flush()
    manifest = {
        "benchmark_id": config["benchmark_id"], "model_id": args.model_id, "scope": args.scope,
        "commands": len(rows), "config_sha256": digest(CONFIG), "predictions_sha256": digest(args.output),
        "gold_fields_sent_to_model": False, "retries": 0,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"LLM predictions complete: {args.model_id}, {len(rows)} commands")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
