"""Exploratory prompt-sensitivity study for Qwen2.5-0.5B validity collapse."""

from __future__ import annotations

import csv
import hashlib
import json
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from run_homebench_development import SERVER
from run_v1_2_diverse_llms import PROMPT as BASE_PROMPT, SCHEMA


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/paired_commands.csv"
DEV = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
WEIGHTS = ROOT / "models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf"
BASELINE = ROOT / "results/phase2/validation_robustness_v1_cross_model_zero_shot/qwen2.5-0.5b/predictions.jsonl"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_qwen05_prompt_sensitivity"

SAFETY_PROMPT = (
    "Classify one Roman Urdu-English smart-home command into action and validity JSON. Treat every validity class as equally important; do not default to valid. "
    "Use this order: malformed if no actionable request; ambiguous if device, room, or action is missing or unclear; unavailable_device if the named device is absent from that room; "
    "unsupported_action if that device cannot perform the requested action; invalid_parameter if a requested value is outside the allowed range; otherwise valid. "
    "Return the requested action when identifiable, including for invalid or unsupported commands, and return an empty action only when none is identifiable. Return JSON only."
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call(endpoint: str, messages: list[dict[str, str]], text: str) -> tuple[str, int]:
    body = json.dumps({"model": "local", "messages": messages + [{"role": "user", "content": text}],
                       "response_format": SCHEMA, "temperature": 0, "top_p": 1, "seed": 2026, "max_tokens": 64}).encode()
    started = time.perf_counter()
    request = Request(endpoint + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        choice = json.load(response)["choices"][0]
    return choice["message"]["content"], round((time.perf_counter() - started) * 1000)


def macro_f1(gold: list[str], predicted: list[str]) -> float:
    labels = sorted(set(gold) | set(predicted)); values = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0; recall = tp / (tp + fn) if tp + fn else 0
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    return sum(values) / len(values)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with DEV.open(encoding="utf-8", newline="") as handle:
        train = [r for r in csv.DictReader(handle) if r["split"] == "train" and r["variation_type"] == "split_specific_colloquial_paraphrase"]
    validity_order = ("valid", "ambiguous", "unavailable_device", "unsupported_action", "invalid_parameter", "malformed")
    demos = [next(r for r in train if r["validity"] == label) for label in validity_order]
    safety_messages = [{"role": "system", "content": SAFETY_PROMPT}]
    six_shot_messages = list(safety_messages)
    for row in demos:
        six_shot_messages.extend(({"role": "user", "content": row["command_text"]},
                                  {"role": "assistant", "content": json.dumps({"action": row["action"], "validity": row["validity"]})}))
    conditions = {"safety_explicit_zero_shot": safety_messages, "safety_explicit_six_shot": six_shot_messages}
    plan = {
        "run_id": "validation-robustness-v1-qwen05-prompt-sensitivity", "status": "frozen_pre_inference",
        "analysis_type": "post-hoc exploratory prompt sensitivity", "diagnostic_sha256": digest(DATA),
        "weights_sha256": digest(WEIGHTS), "baseline_prompt_sha256": hashlib.sha256(BASE_PROMPT.encode()).hexdigest(),
        "safety_prompt_sha256": hashlib.sha256(SAFETY_PROMPT.encode()).hexdigest(),
        "demonstration_ids": [r["command_id"] for r in demos],
        "conditions": ["baseline_zero_shot_reused", *conditions],
        "inference": {"temperature": 0, "top_p": 1, "seed": 2026, "max_tokens": 64},
        "protected_test_read": False, "post_outcome_tuning_prohibited": True,
    }
    plan_path = OUTPUT / "run_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise PermissionError("Existing frozen plan differs")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    with (OUTPUT / "server.log").open("ab") as log:
        server = subprocess.Popen([str(SERVER), "-m", str(WEIGHTS), "--host", "127.0.0.1", "--port", str(port), "-c", "4096", "-np", "1", "-t", "6", "--no-ui"],
                                  stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(180):
                if server.poll() is not None: raise RuntimeError("Model server exited")
                try:
                    with urlopen(endpoint + "/health", timeout=2): break
                except URLError: time.sleep(0.5)
            for condition, messages in conditions.items():
                path = OUTPUT / f"{condition}.jsonl"
                saved = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
                if [x["command_id"] for x in saved] != [r["diagnostic_id"] for r in rows[:len(saved)]]:
                    raise ValueError("Bad resume prefix")
                with path.open("a", encoding="utf-8") as handle:
                    for row in rows[len(saved):]:
                        raw, latency = call(endpoint, messages, row["command_text"])
                        try:
                            value = json.loads(raw); action = value["action"]; validity = value["validity"]; status = "ok"
                        except Exception:
                            action = validity = ""; status = "invalid"
                        item = {"command_id": row["diagnostic_id"], "raw_response": raw, "predicted_action": action,
                                "predicted_validity": validity, "parse_status": status, "latency_ms": latency}
                        saved.append(item); handle.write(json.dumps(item) + "\n"); handle.flush()
                        if len(saved) % 30 == 0: print(condition, len(saved), flush=True)
        finally:
            server.terminate(); server.wait(timeout=15)

    prediction_sets = {"baseline_zero_shot_reused": [json.loads(x) for x in BASELINE.read_text(encoding="utf-8").splitlines()]}
    prediction_sets.update({name: [json.loads(x) for x in (OUTPUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()] for name in conditions})
    results = {}
    for name, predictions in prediction_sets.items():
        ga = [r["action"] for r in rows]; gv = [r["validity"] for r in rows]
        pa = [p["predicted_action"] for p in predictions]; pv = [p["predicted_validity"] for p in predictions]
        results[name] = {"action_accuracy": sum(a == b for a, b in zip(ga, pa, strict=True)) / 450,
                         "action_macro_f1": macro_f1(ga, pa), "validity_accuracy": sum(a == b for a, b in zip(gv, pv, strict=True)) / 450,
                         "validity_macro_f1": macro_f1(gv, pv),
                         "joint_accuracy": sum(a == b and c == d for a, b, c, d in zip(ga, pa, gv, pv, strict=True)) / 450,
                         "validity_prediction_counts": {label: pv.count(label) for label in validity_order},
                         "parse_success_rate": sum(p["parse_status"] == "ok" for p in predictions) / 450}
    report = {"scope": "post-hoc exploratory Qwen2.5-0.5B prompt sensitivity", "protected_test_read": False,
              "demonstration_ids": plan["demonstration_ids"], "results": results}
    report_path = OUTPUT / "summary.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"plan_sha256": digest(plan_path), "baseline_predictions_sha256": digest(BASELINE),
                "condition_prediction_hashes": {name: digest(OUTPUT / f"{name}.jsonl") for name in conditions},
                "summary_sha256": digest(report_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
