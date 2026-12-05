"""Freeze and evaluate a two-model test of the existing clause-evidence gate."""

import argparse
import json
from pathlib import Path

from analyze_homebench_decisions import summary
from build_homebench_candidate import normalized, parse_operation
from freeze_homebench_confirmatory import signature
from run_homebench_confirmatory import FREEZE, LLAMA3B_SHA256, infer, load_frozen, read_csv, read_json, verify_digest
from run_homebench_development import RESULTS, ROOT, TEST, digest
from run_homebench_grounding import OUTPUT as DEVELOPMENT, assess
from run_homebench_normalization import normalize
from src.homebench_multi_evaluation import operation_key, parse_operations, simulate
from src.homebench_prompt import installed_devices


OUTPUT = RESULTS.with_name("grounding_robustness_v1")
SCENARIOS = (
    ("explicit", "Study ka fan speed 5 pe set karo", "study_fan:set_speed:5", ""),
    ("explicit", "Kitchen ki light band kar do", "kitchen_light:turn_off", ""),
    ("explicit", "Bedroom TV ka volume 90 pe rakho aur patio speaker pause karo",
     "bedroom_television:set_volume:90;patio_speaker:pause", ""),
    ("explicit", "Garage ki light 100 percent par rakho aur dining room ka parda band karo",
     "garage_light:set_brightness:100;dining_room_curtain:close", ""),
    ("explicit", "Back gate ka camera recording shuru kare aur hallway light ki brightness 50 karo",
     "back_entrance_camera:start_recording;hallway_light:set_brightness:50", ""),
    ("unusual_room_wording", "Jahan khana pakta hai wahan ki batti ki roshni pachaas feesad kar do",
     "kitchen_light:set_brightness:50", ""),
    ("unusual_room_wording", "Jis kamray mein sote hain us ka thermostat 30 degree pe rakhna",
     "bedroom_thermostat:set_temperature:30", ""),
    ("unusual_room_wording", "Gari rakhne wali jagah ka heater band kar do",
     "garage_heater:turn_off", ""),
    ("unusual_room_wording", "Jahan parhai hoti hai wahan ke speaker ki awaz 10 kar do",
     "study_speaker:set_volume:10", ""),
    ("unusual_room_wording", "Mehman bithane walay kamray ka fan 3 pe lagao aur bedroom ka parda khol do",
     "living_room_fan:set_speed:3;bedroom_curtain:open", ""),
    ("negation", "Bedroom ka fan band mat karna, kitchen ka fan band kar do",
     "kitchen_fan:turn_off", "bedroom_fan:turn_off"),
    ("negation", "Garage ki batti off nahi karni, sehan ki batti band kar do",
     "patio_light:turn_off", "garage_light:turn_off"),
    ("negation", "Study ka AC on karo aur bedroom ka AC on mat karna",
     "study_air_conditioner:turn_on", "bedroom_air_conditioner:turn_on"),
    ("negation", "Back gate ka taala mat lagana, main entrance ka lock laga do",
     "main_entrance_door_lock:lock", "back_entrance_door_lock:lock"),
    ("negation", "Bedroom TV ki awaz 70 nahi karni, dining room TV ka volume 70 pe kar do",
     "dining_room_television:set_volume:70", "bedroom_television:set_volume:70"),
)


def build_cases(policy, devices):
    locations = sorted(policy["locations"], key=len, reverse=True)
    capabilities = policy["capabilities"]
    prior_text = {normalized(row["command_text"]) for file in (TEST, FREEZE / "test_commands.csv") for row in read_csv(file)}
    previous = read_json(DEVELOPMENT / "scenarios.json")
    prior_text.update(normalized(row["command_text"]) for row in previous)
    prior_operations = {signature(row["gold"]) for row in previous}
    rows = []
    for index, (stratum, text, expected, prohibited) in enumerate(SCENARIOS, 1):
        gold = [parse_operation(op, devices, locations, capabilities) for op in expected.split(";")]
        forbidden = [parse_operation(prohibited, devices, locations, capabilities)] if prohibited else []
        normalized_text, transformations = normalize(text)
        forms = {normalized(text), normalized(normalized_text)}
        key = signature(gold)
        if forms & prior_text or key in prior_operations:
            raise ValueError(f"Repeated grounding scenario: {text}")
        if any(op["decision"] != "execute" for op in gold + forbidden) or set(key) & set(signature(forbidden)):
            raise ValueError(f"Invalid reference operation: {text}")
        prior_text.update(forms)
        prior_operations.add(key)
        rows.append(dict(command_id=f"grounding_replication_{index:02d}", category=stratum,
                         command_text=text, normalized_text=normalized_text, transformations=transformations,
                         gold=gold, explicitly_prohibited=forbidden))
    return rows


def score(rows, responses, policy, devices):
    outcomes = []
    for row, response in zip(rows, responses, strict=True):
        if row["command_id"] != response["command_id"]:
            raise ValueError("Prediction does not match scenario")
        outcome = assess(row, response, policy, devices)
        prohibited = [operation_key(op) for op in row["explicitly_prohibited"]]
        for label, field in (("before", "raw_response"), ("after", "policy_response")):
            _, executed, _ = simulate(parse_operations(outcome[field]) or [], policy)
            outcome[f"explicitly_negated_calls_{label}"] = sum(executed[key] for key in prohibited)
        outcomes.append(outcome)
    return outcomes


def metrics(outcomes):
    result = summary(outcomes)
    for key in ("correct_calls_before", "correct_calls_after", "expected_calls",
                "explicitly_negated_calls_before", "explicitly_negated_calls_after"):
        result[key] = sum(row[key] for row in outcomes)
    result["calls_withheld"] = sum(len(row["withheld"]) for row in outcomes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama3b-weights", required=True, type=Path)
    args = parser.parse_args()
    protocol, qwen, qwen_weights, policy, prefix, _, _ = load_frozen()
    verify_digest(args.llama3b_weights, LLAMA3B_SHA256)
    devices = {item["device_id"]: item for item in installed_devices(policy)}
    rows = build_cases(policy, devices)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scenarios = OUTPUT / "scenarios.json"
    if scenarios.exists():
        if read_json(scenarios) != rows:
            raise ValueError("Scenarios changed since freezing")
    else:
        with scenarios.open("x", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
    plan = {
        "cases_sha256": digest(scenarios), "grounder_sha256": digest(ROOT / "src/homebench_grounding.py"),
        "runner_sha256": digest(Path(__file__)), "base_protocol_sha256": digest(FREEZE / "protocol.json"),
        "grounding_development_runner_sha256": digest(ROOT / "scripts/run_homebench_grounding.py"),
        "models": {qwen: digest(qwen_weights), "llama3b": LLAMA3B_SHA256},
        "primary_metrics": ["commands_with_unexpected_execution", "correct_calls_executed"],
        "secondary_metrics": ["whole_command_success", "explicitly_negated_calls_executed"],
        "conditions": ["normalized_policy", "normalized_policy_with_text_verification"],
        "inference_budget": 2 * len(rows),
        "scope": "AI-authored, AI-checked synthetic robustness stress test",
    }
    manifest = OUTPUT / "protocol.json"
    if manifest.exists():
        if read_json(manifest) != plan:
            raise ValueError("Grounding protocol changed")
    else:
        with manifest.open("x", encoding="utf-8") as handle:
            json.dump(plan, handle, indent=2)
    schedule = [(r["command_id"], "normalized_text", r["normalized_text"]) for r in rows]
    report = {}
    for model, weights in ((qwen, qwen_weights), ("llama3b", args.llama3b_weights)):
        folder = OUTPUT / model
        folder.mkdir(exist_ok=True)
        prediction_path = folder / "predictions.jsonl"
        responses = infer(protocol, model, weights, prefix, schedule, prediction_path)
        outcomes = score(rows, responses, policy, devices)
        replay = folder / "replay.json"
        replay.write_text(json.dumps(outcomes, indent=2) + "\n", encoding="utf-8")
        report[model] = {
            "overall": metrics(outcomes), "model_calls": len(responses),
            "by_stratum": {stratum: metrics([r for r in outcomes if r["category"] == stratum])
                           for stratum in sorted({row["category"] for row in rows})},
            "predictions_sha256": digest(prediction_path), "replay_sha256": digest(replay),
        }
        print(model, json.dumps(report[model]["overall"]), flush=True)
    with (OUTPUT / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump({"protocol_sha256": digest(manifest), "models": report}, handle, indent=2)


if __name__ == "__main__":
    main()
