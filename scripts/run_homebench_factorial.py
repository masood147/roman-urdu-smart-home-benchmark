"""Evaluate wording normalization and deterministic decisions on new scenarios."""

import csv
import json
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

from analyze_homebench_decisions import replay, summary
from build_homebench_candidate import parse_operation
from run_homebench_development import (
    DATA, DEMO_IDS, INFERENCE, MODELS, RESULTS, ROOT, SERVER, call_constrained,
    digest, load_policy, response_format, system_prompt,
)
from run_homebench_normalization import normalize
from src.homebench_prompt import installed_devices

MODEL = "qwen3b"
OUTPUT = RESULTS.with_name("development_factorial_v1") / MODEL
SCENARIOS = (
    ("VS", "Hallway ki batti ki roshni assi feesad pe rakh do", "hallway_light:set_brightness:80"),
    ("VS", "Bedroom ke speaker ka volume chalees pe kar do", "bedroom_speaker:set_volume:40"),
    ("IS", "Dining room ke parday ki position do sau percent pe laga do", "dining_room_curtain:set_position:200:invalid_parameter"),
    ("IS", "Kitchen ke thermostat ko athara degree pe karo", "kitchen_thermostat:set_temperature:18:unavailable_device"),
    ("VM", "Patio ki batti pachaas feesad pe karo aur study ka heater chaubees degree pe rakho",
     "patio_light:set_brightness:50;study_heater:set_temperature:24"),
    ("VM", "Living room ka fan chaar number pe karo aur bedroom TV ka volume sattar pe rakh do",
     "living_room_fan:set_speed:4;bedroom_television:set_volume:70"),
    ("IM", "Bedroom fan barah number pe karo aur garage ke TV ka channel das pe karo",
     "bedroom_fan:set_speed:12:invalid_parameter;garage_television:set_channel:10:unavailable_device"),
    ("IM", "Hallway plug ki brightness bees feesad pe karo aur patio AC ko baees degree pe kar do",
     "hallway_smart_plug:set_brightness:20:unavailable_device;patio_air_conditioner:set_temperature:22:unavailable_device"),
    ("IM", "Dining speaker ka volume ek sau chalees pe karo aur study fan ki brightness assi feesad pe karo",
     "dining_room_speaker:set_volume:140:invalid_parameter;study_fan:set_brightness:80:unsupported_action"),
    ("MM", "Kitchen fan ko teen number pe kar do aur garage heater paintalees degree pe rakh do",
     "kitchen_fan:set_speed:3;garage_heater:set_temperature:45:invalid_parameter"),
    ("MM", "Study ka parda pachis percent pe kar do aur kitchen camera ki recording start krdo",
     "study_curtain:set_position:25;kitchen_camera:start_recording::unavailable_device"),
    ("MM", "Bedroom AC tees degree pe karo aur living room plug ka volume das pe rakh do",
     "bedroom_air_conditioner:set_temperature:30;living_room_smart_plug:set_volume:10:unsupported_action"),
)


def assemble_cases(policy, devices):
    locations = sorted(policy["locations"], key=len, reverse=True)
    rows = []
    for index, (category, raw, specs) in enumerate(SCENARIOS, 1):
        gold = [parse_operation(spec, devices, locations, policy["capabilities"]) for spec in specs.split(";")]
        normalized, changes = normalize(raw)
        if normalized == raw:
            raise ValueError(f"No normalization for scenario {index}")
        rows.append({"command_id": f"factorial_{index:02d}", "category": category, "raw_text": raw,
                     "normalized_text": normalized, "transformations": changes, "gold": gold})
    return rows


def main():
    policy = load_policy()
    devices = {item["device_id"]: item["device_type"] for item in installed_devices(policy)}
    cases = assemble_cases(policy, devices)
    weights = ROOT / "models/llm" / MODELS[MODEL]
    base = RESULTS.with_name("development_json_constrained_v1") / MODEL / "summary.json"
    reference = json.loads(base.read_text(encoding="utf-8"))
    settings = {"weights_sha256": digest(weights), "data_sha256": digest(DATA), "system_prompt": system_prompt(policy),
                "demonstration_ids": DEMO_IDS, "inference": INFERENCE, "response_format": response_format()}
    if any(reference[key] != value for key, value in settings.items()):
        raise ValueError("Four-shot settings differ from the verified development run")
    with DATA.open(encoding="utf-8", newline="") as handle:
        development = {row["command_id"]: row for row in csv.DictReader(handle)}
    prefix = [{"role": "system", "content": settings["system_prompt"]}]
    for demo in (development[key] for key in DEMO_IDS):
        prefix.extend(({"role": "user", "content": demo["command_text"]},
                       {"role": "assistant", "content": '{"operations":' + demo["gold_operations"] + "}"}))
    OUTPUT.mkdir(parents=True)
    candidates = OUTPUT / "scenarios.json"
    candidates.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    predictions = OUTPUT / "predictions.jsonl"
    results = {"raw_text": [], "normalized_text": []}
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
                    raise RuntimeError("Local model exited")
                try:
                    with urlopen(endpoint + "/health", timeout=2):
                        break
                except URLError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Local model did not become ready")
            with predictions.open("x", encoding="utf-8") as handle:
                for index, case in enumerate(cases):
                    order = tuple(results) if index % 2 == 0 else tuple(reversed(results))
                    for variant in order:
                        raw, latency, finish = call_constrained(
                            endpoint, MODEL, prefix + [{"role": "user", "content": case[variant]}])
                        record = replay(dict(case, raw_response=raw), case["gold"], policy, devices)
                        record.update(variant=variant, latency_ms=latency, finish_reason=finish)
                        results[variant].append(record)
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        handle.flush()
        finally:
            server.terminate()
            server.wait(timeout=15)
    report = {
        "scope": "exploratory_fresh_wording_development", "scenario_count": len(cases),
        "model_calls": sum(map(len, results.values())),
        "scenarios_sha256": digest(candidates), "predictions_sha256": digest(predictions),
        "settings": settings,
        "metrics": {variant: {"overall": summary(rows), "by_category": {
            category: summary([row for row in rows if row["category"] == category])
            for category in sorted({row["category"] for row in rows})}} for variant, rows in results.items()},
    }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for variant, metrics in report["metrics"].items():
        for condition in ("raw", "policy"):
            scores = metrics["overall"][condition]
            print(variant, condition, {key: scores[key] for key in (
                "command_successes", "operation_f1", "exact_rejected_operations", "unexpected_executed_operations")})


if __name__ == "__main__":
    main()
