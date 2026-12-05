"""Compare a two-stage clause resolver with saved direct four-shot predictions."""

import csv
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from run_homebench_development import (
    DATA, DEMO_IDS, INFERENCE, MODELS, RESULTS, ROOT, SERVER, digest,
    evaluate_command, load_policy, response_format, summarize, system_prompt,
)
from src.homebench_multi_evaluation import parse_operations


MODEL = "qwen3b"
BASELINE = RESULTS.with_name("development_json_constrained_v1") / MODEL
OUTPUT = RESULTS.with_name("development_decomposition_v1") / MODEL
SPLIT_PROMPT = (
    "Split one Roman Urdu-English smart-home request into its requested action clauses. "
    "Keep original words and numbers. Preserve the device, room, action and arguments in each clause. "
    "Include invalid and ambiguous requests. Preserve order. Do not invent actions. "
    'If there is only one request or the text is unclear, return it unchanged as one clause. '
    'Return JSON only, for example {"clauses":["bedroom light on kar do","kitchen fan band karo"]}.'
)
CLAUSE_PROMPT = (
    "The final input is a single clause extracted from a larger command or a standalone request. "
    "Resolve exactly the operation requested by this clause. Return one operation."
)


def complete(endpoint, messages, schema):
    payload = {
        "model": MODEL, "messages": messages, "response_format": schema,
        "temperature": INFERENCE["temperature"], "top_p": INFERENCE["top_p"],
        "seed": INFERENCE["seed"], "max_tokens": INFERENCE["max_output_tokens"],
    }
    request = Request(endpoint + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        result = json.load(response)["choices"][0]
    return {"raw_response": result["message"]["content"], "finish_reason": result["finish_reason"]}


def read_clauses(raw):
    try:
        result = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(result, dict) or set(result) != {"clauses"}:
        return None
    clauses = result["clauses"]
    if not isinstance(clauses, list) or not 1 <= len(clauses) <= 4:
        return None
    if not all(isinstance(clause, str) and clause.strip() for clause in clauses):
        return None
    return clauses


def evaluate_row(endpoint, row, resolution, split_schema, single_schema, policy):
    started = time.perf_counter()
    split = complete(endpoint, [{"role": "system", "content": SPLIT_PROMPT},
                                {"role": "user", "content": row["command_text"]}], split_schema)
    clauses = read_clauses(split["raw_response"])
    operations = []
    calls = []
    for clause in clauses or []:
        call = complete(endpoint, resolution + [{"role": "user", "content": clause}], single_schema)
        calls.append(call)
        parsed = parse_operations(call["raw_response"])
        if parsed is not None and len(parsed) == 1:
            operations.extend(parsed)
    complete_response = clauses and len(operations) == len(clauses)
    raw = json.dumps({"operations": operations}) if complete_response else ""
    scores = evaluate_command(raw, json.loads(row["gold_operations"]), policy)
    scores.pop("final_state")
    return {
        "command_id": row["command_id"], "category": row["category"], "split_response": split,
        "clauses": clauses, "resolution_responses": calls, "raw_response": raw,
        "scores": scores, "latency_ms": round((time.perf_counter() - started) * 1000),
        "finish_reason": "stop" if complete_response else "pipeline_failure",
    }


def main():
    policy = load_policy()
    weights = ROOT / "models/llm" / MODELS[MODEL]
    baseline_path = BASELINE / "four_shot.jsonl"
    baseline_summary = json.loads((BASELINE / "summary.json").read_text(encoding="utf-8"))
    prompt = system_prompt(policy)
    if (baseline_summary["weights_sha256"] != digest(weights)
            or baseline_summary["data_sha256"] != digest(DATA)
            or baseline_summary["system_prompt"] != prompt
            or baseline_summary["demonstration_ids"] != DEMO_IDS
            or baseline_summary["inference"] != INFERENCE
            or baseline_summary["response_format"] != response_format()):
        raise ValueError("Development baseline inputs changed")
    baseline = [json.loads(line) for line in baseline_path.read_text(encoding="utf-8").splitlines()]
    with DATA.open(encoding="utf-8", newline="") as handle:
        data = {row["command_id"]: row for row in csv.DictReader(handle)}
    demos = [data[command_id] for command_id in DEMO_IDS]
    demo_groups = {row["semantic_group_id"] for row in demos}
    rows = [data[item["command_id"]] for item in baseline]
    if len(rows) != 12 or any(row["semantic_group_id"] in demo_groups for row in rows):
        raise ValueError("Unexpected scored development membership")
    resolution = [{"role": "system", "content": prompt + "\n" + CLAUSE_PROMPT}]
    for demo in demos:
        for clause, operation in zip(demo["command_text"].split(" aur "),
                                     json.loads(demo["gold_operations"]), strict=True):
            resolution.extend(({"role": "user", "content": clause},
                               {"role": "assistant", "content": json.dumps({"operations": [operation]})}))
    split_schema = {"type": "json_schema", "json_schema": {"name": "clauses", "strict": True, "schema": {
        "type": "object", "required": ["clauses"], "additionalProperties": False,
        "properties": {"clauses": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string"}}},
    }}}
    single_schema = response_format()
    single_schema["json_schema"]["schema"]["properties"]["operations"]["maxItems"] = 1
    OUTPUT.mkdir(parents=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    with (OUTPUT / "server.log").open("wb") as log:
        server = subprocess.Popen(
            [str(SERVER), "-m", str(weights), "--host", "127.0.0.1", "--port", str(port),
             "-c", "8192", "-np", "1", "-t", "6", "--no-ui"],
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("Local model exited. See server.log.")
                try:
                    with urlopen(endpoint + "/health", timeout=2):
                        break
                except URLError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Local model did not become ready.")
            scored = []
            with (OUTPUT / "predictions.jsonl").open("x", encoding="utf-8") as handle:
                for row in rows:
                    result = evaluate_row(endpoint, row, resolution, split_schema, single_schema, policy)
                    scored.append(result)
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    handle.flush()
        finally:
            server.terminate()
            server.wait(timeout=15)
    direct = summarize(baseline)
    decomposed = summarize(scored)
    report = {
        "scope": "development_only", "direct": direct, "decomposed": decomposed,
        "comparison_note": "The two-stage condition splits the same four source demonstrations into six single-clause examples.",
        "by_category": {
            category: {"direct": summarize([r for r in baseline if r["category"] == category]),
                       "decomposed": summarize([r for r in scored if r["category"] == category])}
            for category in sorted({row["category"] for row in rows})
        },
        "model_calls": sum(1 + len(row["resolution_responses"]) for row in scored),
        "baseline_sha256": digest(baseline_path), "data_sha256": digest(DATA), "weights_sha256": digest(weights),
        "predictions_sha256": digest(OUTPUT / "predictions.jsonl"), "inference": INFERENCE,
        "split_prompt": SPLIT_PROMPT, "split_schema": split_schema, "resolution_schema": single_schema,
        "resolution_prefix": resolution, "demonstration_ids": DEMO_IDS,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"direct": direct, "decomposed": decomposed, "model_calls": report["model_calls"]}, indent=2))


if __name__ == "__main__":
    main()
