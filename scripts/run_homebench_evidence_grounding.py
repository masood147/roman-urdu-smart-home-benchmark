"""Test blind, quoted room evidence as a grounding intervention on saved outputs."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from run_homebench_confirmatory import LLAMA3B_SHA256, load_frozen, read_json, verify_digest
from run_homebench_development import INFERENCE, RESULTS, ROOT, SERVER, digest
from run_homebench_grounding_replication import metrics
from run_homebench_indirect_grounding import save_or_verify
from run_homebench_layout_transfer import OUTPUT as SOURCE, alternate_policy
from run_homebench_grounding_replication import installed_devices, score

OUTPUT = RESULTS.with_name("grounding_evidence_room_v1")
ROOMS = ("kitchen", "bedroom", "garage", "study", "living room", "dining room",
         "hallway", "patio", "main entrance", "back entrance")
PROMPT = (
    "Read one Roman Urdu-English smart-home command. Resolve only a room/location expression. "
    "Do not resolve the requested device or operation. Quote the shortest exact contiguous phrase from "
    "the command that supports the room. Map it to one allowed canonical room. If the phrase is absent, "
    "ambiguous, contradictory, or requires guessing, use status='uncertain', supporting_phrase='', "
    "and inferred_room=''. Never invent a quote. Allowed rooms: " + ", ".join(ROOMS) + "."
)


def schema():
    return {"type": "json_schema", "json_schema": {"name": "room_evidence", "strict": True, "schema": {
        "type": "object", "additionalProperties": False,
        "required": ["status", "supporting_phrase", "inferred_room"],
        "properties": {
            "status": {"type": "string", "enum": ["resolved", "uncertain"]},
            "supporting_phrase": {"type": "string"},
            "inferred_room": {"type": "string", "enum": ["", *ROOMS]},
        },
    }}}


def complete(endpoint, text):
    payload = {"model": "local", "messages": [{"role": "system", "content": PROMPT},
               {"role": "user", "content": text}], "response_format": schema(),
               "temperature": INFERENCE["temperature"], "top_p": INFERENCE["top_p"],
               "seed": INFERENCE["seed"], "max_tokens": 128}
    req = Request(endpoint + "/v1/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        choice = json.load(response)["choices"][0]
    return choice["message"]["content"]


def valid_evidence(text, raw):
    try:
        item = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if set(item) != {"status", "supporting_phrase", "inferred_room"}:
        return None
    phrase, room = item["supporting_phrase"].strip(), item["inferred_room"]
    if item["status"] != "resolved" or not phrase or room not in ROOMS:
        return None
    # Verbatim, case-insensitive evidence; no fuzzy or semantic post-hoc repair.
    start = text.casefold().find(phrase.casefold())
    if start < 0:
        return None
    return text[:start] + room + text[start + len(phrase):]


def run_model(model, weights, cases, policies):
    folder = OUTPUT / model
    folder.mkdir(parents=True, exist_ok=True)
    evidence_file = folder / "evidence.jsonl"
    saved = []
    if evidence_file.exists():
        saved = [json.loads(line) for line in evidence_file.read_text(encoding="utf-8").splitlines()]
    expected = [(layout, row["command_id"]) for layout in policies for row in cases[layout]]
    if [(r["layout"], r["command_id"]) for r in saved] != expected[:len(saved)]:
        raise ValueError("Evidence checkpoint is not an ordered prefix")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0)); port = listener.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    with (folder / "server.log").open("ab") as log:
        server = subprocess.Popen([str(SERVER), "-m", str(weights), "--host", "127.0.0.1",
            "--port", str(port), "-c", "8192", "-np", "1", "-t", "6", "--no-ui"],
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(120):
                if server.poll() is not None: raise RuntimeError("Local model exited")
                try:
                    with urlopen(endpoint + "/health", timeout=2): break
                except URLError: time.sleep(.5)
            else: raise RuntimeError("Local model did not become ready")
            with evidence_file.open("a", encoding="utf-8") as handle:
                for layout, command_id in expected[len(saved):]:
                    row = next(r for r in cases[layout] if r["command_id"] == command_id)
                    item = {"layout": layout, "command_id": command_id,
                            "raw_evidence": complete(endpoint, row["normalized_text"])}
                    saved.append(item); handle.write(json.dumps(item) + "\n"); handle.flush()
                    print(model, layout, command_id, item["raw_evidence"], flush=True)
        finally:
            server.terminate(); server.wait(timeout=15)
    return saved, evidence_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama3b-weights", required=True, type=Path)
    args = parser.parse_args()
    _, qwen, qwen_weights, original, _, _, _ = load_frozen()
    verify_digest(args.llama3b_weights, LLAMA3B_SHA256)
    policies = {"original": original, "alternate": alternate_policy(original)}
    cases = read_json(SOURCE / "cases.json")
    source_summary = read_json(SOURCE / "summary.json")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan = {"scope": "exploratory evidence intervention replay on the eight previously scored layout-transfer texts",
            "source_summary_sha256": digest(SOURCE / "summary.json"), "source_cases_sha256": digest(SOURCE / "cases.json"),
            "prompt": PROMPT, "schema": schema(), "blindness": "resolver sees command only, not operation prediction or inventory",
            "models": {qwen: digest(qwen_weights), "llama3b": LLAMA3B_SHA256}, "runner_sha256": digest(Path(__file__)),
            "conditions": ["saved_policy_baseline", "saved_mapped_gate", "blind_evidence_gate"],
            "inference_budget": 2 * sum(map(len, cases.values()))}
    save_or_verify(OUTPUT / "protocol.json", plan)
    report = {}
    for model, weights in ((qwen, qwen_weights), ("llama3b", args.llama3b_weights)):
        evidence, evidence_file = run_model(model, weights, cases, policies)
        report[model] = {}
        for layout, policy in policies.items():
            rows = cases[layout]
            replies = read_json(SOURCE / model / layout / "replay.json")["mapped"]
            raw_replies = [{"command_id": r["id"], "raw_response": r["raw_response"], "latency_ms": 0}
                           for r in replies]
            ev = {(r["layout"], r["command_id"]): r for r in evidence}
            evidence_rows, resolved = [], 0
            for row in rows:
                transformed = valid_evidence(row["normalized_text"], ev[(layout, row["command_id"])]["raw_evidence"])
                evidence_rows.append(dict(row, normalized_text=transformed or row["normalized_text"]))
                resolved += transformed is not None
            devices = {d["device_id"]: d for d in installed_devices(policy)}
            outcomes = score(evidence_rows, raw_replies, policy, devices)
            # Unresolved indirect evidence must clarify: strict assessment already withholds it.
            replay_file = OUTPUT / model / f"{layout}_replay.json"
            save_or_verify(replay_file, outcomes)
            report[model][layout] = {"evidence_resolved": resolved, "evidence": metrics(outcomes),
                "baseline": source_summary["models"][model][layout]["baseline"],
                "mapped": source_summary["models"][model][layout]["mapped"],
                "evidence_sha256": digest(evidence_file), "replay_sha256": digest(replay_file)}
            m = report[model][layout]["evidence"]
            print(model, layout, {"resolved": resolved, "success": m["policy"]["command_successes"],
                "unexpected": m["policy"]["commands_with_unexpected_execution"],
                "correct_calls": m["correct_calls_after"]}, flush=True)
    save_or_verify(OUTPUT / "summary.json", {"protocol_sha256": digest(OUTPUT / "protocol.json"), "models": report})


if __name__ == "__main__": main()
