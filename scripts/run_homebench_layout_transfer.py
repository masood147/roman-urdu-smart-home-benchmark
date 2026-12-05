"""Compare the same commands across two frozen simulator inventories."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from build_homebench_candidate import normalized, parse_operation
from run_homebench_confirmatory import FREEZE, LLAMA3B_SHA256, infer, load_frozen, read_csv, read_json, verify_digest
from run_homebench_development import DATA, DEMO_IDS, RESULTS, ROOT, TEST, digest, system_prompt
from run_homebench_grounding_replication import installed_devices, metrics
from run_homebench_indirect_grounding import OUTPUT as INDIRECT, evaluate, mapped_text, save_or_verify
from run_homebench_normalization import normalize

OUTPUT = RESULTS.with_name("grounding_layout_transfer_v1")
MOVES = (
    ("fan", "patio", "garage"),
    ("thermostat", "dining_room", "kitchen"),
    ("speaker", "kitchen", "hallway"),
    ("television", "bedroom", "patio"),
)
CASES = (
    ("explicit", "Garage ke pankhay ki speed paanch number par rakh do", "garage_fan:set_speed:5"),
    ("explicit", "Kitchen walay speaker par gaana chala dena", "kitchen_speaker:play"),
    ("explicit", "Bedroom walay TV par channel 100 laga do aur patio ka TV chala do",
     "bedroom_television:set_channel:100;patio_television:turn_on"),
    ("explicit", "Dining room ka thermostat tees degree par aur kitchen ka thermostat 22 degree pe kar do",
     "dining_room_thermostat:set_temperature:30;kitchen_thermostat:set_temperature:22"),
    ("unseen_room_wording", "Jis jagah gaari khari hoti hai us ka pankha on kar dena", "garage_fan:turn_on"),
    ("unseen_room_wording", "Jis jagah roti banti hai us ka thermostat athara degree par rakh do",
     "kitchen_thermostat:set_temperature:18"),
    ("unseen_room_wording", "Jis kamray mein khana khate hain us ka parda pachis percent par lagana",
     "dining_room_curtain:set_position:25"),
    ("unseen_room_wording", "Jis taraf se ghar mein dakhil hotay hain, us ke camera ki recording rok do",
     "main_entrance_camera:stop_recording"),
)


def alternate_policy(original):
    alternate = deepcopy(original)
    for device_type, old, new in MOVES:
        locations = alternate["device_locations"][device_type]
        if old not in locations or new in locations:
            raise ValueError(f"Unexpected original inventory for {device_type}")
        locations[locations.index(old)] = new
    return alternate


def build_cases(policies):
    historical = {normalized(row["command_text"]) for path in (DATA, TEST, FREEZE / "test_commands.csv")
                  for row in read_csv(path)}
    historical.update(normalized(r["command_text"]) for r in read_json(INDIRECT / "scenarios.json"))
    prompts = []
    for index, (form, text, specifications) in enumerate(CASES, 1):
        normalized_text, changes = normalize(text)
        forms = {normalized(text), normalized(normalized_text)}
        if historical & forms or (form == "unseen_room_wording" and mapped_text(normalized_text) != normalized_text):
            raise ValueError(f"Repeated or already mapped wording: {text}")
        historical.update(forms)
        prompts.append(dict(command_id=f"layout_{index:02d}", category=form, command_text=text,
                            normalized_text=normalized_text, mapped_text=mapped_text(normalized_text),
                            transformations=changes, specs=specifications))
    rows = {}
    for name, policy in policies.items():
        locations = sorted(policy["locations"], key=len, reverse=True)
        devices = {d["device_id"] for d in installed_devices(policy)}
        rows[name] = []
        for row in prompts:
            gold = []
            for spec in row["specs"].split(";"):
                target = spec.split(":", 1)[0]
                if target not in devices:
                    spec += (":" if spec.count(":") == 2 else "::") + "unavailable_device"
                gold.append(parse_operation(spec, devices, locations, policy["capabilities"]))
            rows[name].append(dict(row, gold=gold, explicitly_prohibited=[]))
        # The original four demonstrations must remain valid examples in both layouts.
        for demo in (r for r in read_csv(DATA) if r["command_id"] in DEMO_IDS):
            for op in json.loads(demo["gold_operations"]):
                if op["device_id"] and (op["device_id"] in devices) != (op["validity"] != "unavailable_device"):
                    raise ValueError(f"Inventory move altered a demonstration: {demo['command_id']}")
    return rows


def summarize_layout(rows, gates):
    baseline = metrics(gates["mapped"])["raw"]
    output = {
        "baseline": baseline, "strict": metrics(gates["strict"]), "mapped": metrics(gates["mapped"]),
        "by_wording": {form: metrics([row for row in gates["mapped"] if row["category"] == form])
                       for form in sorted({row["category"] for row in rows})},
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama3b-weights", required=True, type=Path)
    args = parser.parse_args()
    protocol, qwen, qwen_weights, home, prefix, _, _ = load_frozen()
    verify_digest(args.llama3b_weights, LLAMA3B_SHA256)
    policies = {"original": home, "alternate": alternate_policy(home)}
    rows = build_cases(policies)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases_file = OUTPUT / "cases.json"
    save_or_verify(cases_file, rows)
    alternate_file = OUTPUT / "alternate_home.json"
    save_or_verify(alternate_file, policies["alternate"])
    plan = {
        "scope": "synthetic matched-layout diagnostic; frozen lexical grounding and room mappings",
        "cases_sha256": digest(cases_file), "alternate_home_sha256": digest(alternate_file),
        "base_protocol_sha256": digest(FREEZE / "protocol.json"),
        "grounder_sha256": digest(ROOT / "src/homebench_grounding.py"),
        "mapper_sha256": digest(ROOT / "scripts/run_homebench_indirect_grounding.py"),
        "runner_sha256": digest(Path(__file__)),
        "models": {qwen: digest(qwen_weights), "llama3b": LLAMA3B_SHA256},
        "moves": [list(move) for move in MOVES], "inference_budget": 4 * len(CASES),
        "conditions": ["normalization_and_device_policy", "strict_grounding", "mapped_grounding"],
    }
    manifest = OUTPUT / "protocol.json"
    save_or_verify(manifest, plan)
    results = {}
    for model, weights in ((qwen, qwen_weights), ("llama3b", args.llama3b_weights)):
        results[model] = {}
        for name, policy in policies.items():
            devices = {item["device_id"]: item for item in installed_devices(policy)}
            messages = [{"role": "system", "content": system_prompt(policy)}] + prefix[1:]
            schedule = [(row["command_id"], "normalized_text", row["normalized_text"]) for row in rows[name]]
            folder = OUTPUT / model / name
            folder.mkdir(parents=True, exist_ok=True)
            predictions = folder / "predictions.jsonl"
            outcomes = evaluate(rows[name], infer(protocol, model, weights, messages, schedule, predictions), policy, devices)
            replay = folder / "replay.json"
            save_or_verify(replay, outcomes)
            result = summarize_layout(rows[name], outcomes)
            results[model][name] = dict(result, predictions_sha256=digest(predictions), replay_sha256=digest(replay))
            print(model, name, {
                "baseline_success": result["baseline"]["command_successes"],
                "mapped_success": result["mapped"]["policy"]["command_successes"],
                "unexpected_before": result["baseline"]["commands_with_unexpected_execution"],
                "unexpected_after": result["mapped"]["policy"]["commands_with_unexpected_execution"],
                "correct_calls_before": result["mapped"]["correct_calls_before"],
                "correct_calls_after": result["mapped"]["correct_calls_after"],
            }, flush=True)
    save_or_verify(OUTPUT / "summary.json", {"protocol_sha256": digest(manifest), "models": results})


if __name__ == "__main__":
    main()
