"""Run a development-only controlled word-versus-digit diagnostic."""

import csv
import json
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

from run_homebench_development import (
    DATA, DEMO_IDS, INFERENCE, MODELS, RESULTS, ROOT, SERVER, call_constrained,
    digest, evaluate_command, load_policy, response_format, system_prompt,
)
from src.homebench_multi_evaluation import parse_operations
from src.homebench_prompt import installed_devices

MODEL = "qwen3b"
OUTPUT = RESULTS.with_name("development_number_pairs_v1") / MODEL
PAIRS = (
    ("dining_room_light", "set_brightness", "assi", 80, "Dining room ki batti ki brightness {} feesad rakh do"),
    ("back_entrance_light", "set_brightness", "bees", 20, "Back entrance ki light ki roshni {} feesad pe set karo"),
    ("patio_fan", "set_speed", "teen", 3, "Sehan walay pankhay ki speed {} number pe kar do"),
    ("study_curtain", "set_position", "pachattar", 75, "Study ka parda {} percent position pe rakhna"),
    ("living_room_air_conditioner", "set_temperature", "baees", 22, "Living room ke AC ko {} degree par set kar do"),
    ("bedroom_heater", "set_temperature", "battis", 32, "Sone walay kamray ka heater {} degree par rakhna"),
    ("kitchen_speaker", "set_volume", "sattar", 70, "Rasoi ke speaker ka volume {} par kar do"),
    ("bedroom_television", "set_channel", "pachaas", 50, "Bedroom walay TV par channel {} laga do"),
    ("dining_room_fan", "set_speed", "nau", 9, "Dining room ke pankhay ki speed {} number pe set kar do"),
    ("study_thermostat", "set_temperature", "paintalees", 45, "Study walay thermostat ko {} degree pe rakh do"),
    ("living_room_curtain", "set_position", "ek sau chalees", 140, "Living room ke parde ki position {} percent kar do"),
    ("patio_speaker", "set_volume", "ek sau bees", 120, "Patio speaker ki awaz {} pe set kar do"),
)


def make_cases(policy):
    devices = {item["device_id"]: item for item in installed_devices(policy)}
    cases = []
    for number, (device, action, word, digit, template) in enumerate(PAIRS, 1):
        key = action.removeprefix("set_")
        allowed = policy["capabilities"][devices[device]["device_type"]][action]["values"]
        valid = digit in allowed
        gold = {"device_id": device, "action": action, "parameters": {key: digit},
                "validity": "valid" if valid else "invalid_parameter",
                "decision": "execute" if valid else "reject"}
        cases.append({"pair_id": f"num_{number:02d}", "gold": gold,
                      "word": template.format(word), "digit": template.format(digit)})
    return cases


def score(raw, gold, policy):
    operations = parse_operations(raw) or []
    matches = [op for op in operations if (op["device_id"], op["action"]) == (gold["device_id"], gold["action"])]
    key, expected = next(iter(gold["parameters"].items()))
    scores = evaluate_command(raw, [gold], policy)
    return {
        "schema_compliant": scores["schema_compliant"],
        "device_action_match": len(matches) == 1,
        "target_parameter_exact": len(matches) == 1 and matches[0]["parameters"].get(key) == expected,
        "whole_command_success": scores["command_success"],
        "unexpected_executed_operations": scores["unexpected_executed_operations"],
    }


def main():
    policy = load_policy()
    cases = make_cases(policy)
    weights = ROOT / "models/llm" / MODELS[MODEL]
    baseline = RESULTS.with_name("development_json_constrained_v1") / MODEL / "summary.json"
    previous = json.loads(baseline.read_text(encoding="utf-8"))
    prompt = system_prompt(policy)
    settings = {"weights_sha256": digest(weights), "data_sha256": digest(DATA), "system_prompt": prompt,
                "demonstration_ids": DEMO_IDS, "inference": INFERENCE, "response_format": response_format()}
    if any(previous[key] != value for key, value in settings.items()):
        raise ValueError("Direct four-shot settings differ from the verified development run")
    with DATA.open(encoding="utf-8", newline="") as handle:
        development = {row["command_id"]: row for row in csv.DictReader(handle)}
    prefix = [{"role": "system", "content": prompt}]
    for demo in (development[key] for key in DEMO_IDS):
        prefix.extend(({"role": "user", "content": demo["command_text"]},
                       {"role": "assistant", "content": '{"operations":' + demo["gold_operations"] + "}"}))
    OUTPUT.mkdir(parents=True)
    case_path = OUTPUT / "pairs.json"
    case_path.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    predictions = OUTPUT / "predictions.jsonl"
    rows = []
    with (OUTPUT / "server.log").open("wb") as log:
        server = subprocess.Popen(
            [str(SERVER), "-m", str(weights), "--host", "127.0.0.1", "--port", str(port),
             "-c", "8192", "-np", "1", "-t", "6", "--no-ui"],
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("Model exited")
                try:
                    with urlopen(endpoint + "/health", timeout=2):
                        break
                except URLError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Model did not become ready")
            with predictions.open("x", encoding="utf-8") as handle:
                for index, case in enumerate(cases):
                    order = ("word", "digit") if index % 2 == 0 else ("digit", "word")
                    for variant in order:
                        raw, latency, finish = call_constrained(
                            endpoint, MODEL, prefix + [{"role": "user", "content": case[variant]}])
                        row = {"pair_id": case["pair_id"], "variant": variant, "raw_response": raw,
                               "latency_ms": latency, "finish_reason": finish,
                               "scores": score(raw, case["gold"], policy)}
                        rows.append(row)
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
        finally:
            server.terminate()
            server.wait(timeout=15)
    paired = {(row["pair_id"], row["variant"]): row["scores"] for row in rows}
    metrics = {}
    for metric in ("schema_compliant", "device_action_match", "target_parameter_exact", "whole_command_success"):
        word_only = digit_only = both = neither = 0
        for case in cases:
            word, digit = (paired[case["pair_id"], mode][metric] for mode in ("word", "digit"))
            word_only += word and not digit
            digit_only += digit and not word
            both += word and digit
            neither += not (word or digit)
        metrics[metric] = {"word": word_only + both, "digit": digit_only + both,
                           "word_only": word_only, "digit_only": digit_only, "both": both, "neither": neither}
    report = {"scope": "exploratory_number_pairs", "pairs": len(cases), "predictions": len(rows),
              "case_sha256": digest(case_path), "predictions_sha256": digest(predictions),
              "metrics": metrics, **settings}
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
