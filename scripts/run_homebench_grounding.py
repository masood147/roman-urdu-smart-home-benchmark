"""Evaluate a command-evidence gate on 12 new synthetic development scenarios."""

from collections import Counter
import json

from analyze_homebench_decisions import replay, summary
from build_homebench_candidate import parse_operation
from run_homebench_confirmatory import infer, load_frozen
from run_homebench_development import RESULTS, digest, evaluate_command
from run_homebench_normalization import normalize
from src.homebench_grounding import evidence
from src.homebench_multi_evaluation import parse_operations, simulate
from src.homebench_prompt import installed_devices

OUTPUT = RESULTS.with_name("development_grounding_v1") / "qwen3b"
CASES = (
    ("VS", "Study ki batti ki roshni assi feesad par rakh do", "study_light:set_brightness:80"),
    ("VS", "Bedroom ke parday ko band kar dena", "bedroom_curtain:close"),
    ("VS", "Rasoi mein speaker ka volume das pe laga do", "kitchen_speaker:set_volume:10"),
    ("IS", "Patio ka AC dry mode mein kar do", "patio_air_conditioner:set_mode:dry:unavailable_device"),
    ("IS", "Garage wali light ki roshni 135 percent pe karna", "garage_light:set_brightness:135:invalid_parameter"),
    ("VM", "Raahdari ki batti on karo aur dining room ka fan speed 4 par karna",
     "hallway_light:turn_on;dining_room_fan:set_speed:4"),
    ("VM", "Sehan ka parda pachaas percent pe set karo aur kitchen ka smart plug band karo",
     "patio_curtain:set_position:50;kitchen_smart_plug:turn_off"),
    ("IM", "Study TV ka channel das pe karo aur bedroom ke parday ko dry mode par laga do",
     "study_television:set_channel:10:unavailable_device;bedroom_curtain:set_mode:dry:unsupported_action"),
    ("IM", "Garage ke camera ki awaz 40 pe karo aur kitchen fan ki speed barah number par karna",
     "garage_camera:set_volume:40:unsupported_action;kitchen_fan:set_speed:12:invalid_parameter"),
    ("MM", "Bedroom AC chaubees degree par set karo aur hallway speaker ka volume 70 par karo",
     "bedroom_air_conditioner:set_temperature:24;hallway_speaker:set_volume:70:unavailable_device"),
    ("MM", "Back gate ki batti ki roshni bees feesad par karo aur garage plug ka channel 10 karna",
     "back_entrance_light:set_brightness:20;garage_smart_plug:set_channel:10:unsupported_action"),
    ("MM", "Dining room ka TV band kar do aur living room ke fan ki speed 9 par lagao",
     "dining_room_television:turn_off;living_room_fan:set_speed:9:invalid_parameter"),
)


def guard(raw, text, devices):
    operations = parse_operations(raw)
    if operations is None:
        return raw, []
    used_clauses = set()
    withheld = []
    grounded = []
    for operation in operations:
        if operation["decision"] == "execute":
            clause = evidence(operation, text, devices)
            if clause is None or clause in used_clauses:
                withheld.append(operation)
                operation = dict(operation, decision="clarify")
            else:
                used_clauses.add(clause)
        grounded.append(operation)
    return json.dumps({"operations": grounded}), withheld


def assess(row, reply, policy, installed):
    types = {name: device["device_type"] for name, device in installed.items()}
    base = replay(dict(row, raw_response=reply["raw_response"]), row["gold"], policy, types)
    guarded, withheld = guard(base["policy_response"], row["normalized_text"], installed)
    after = evaluate_command(guarded, row["gold"], policy)
    after.pop("final_state")
    _, expected, _ = simulate(row["gold"], policy)
    _, original_calls, _ = simulate(parse_operations(base["policy_response"]) or [], policy)
    _, gated_calls, _ = simulate(parse_operations(guarded) or [], policy)
    if gated_calls - original_calls:
        raise ValueError("Grounding must never add an executable call")
    return dict(base, raw=base["policy"], policy=after, raw_response=base["policy_response"],
                policy_response=guarded, withheld=withheld, latency_ms=reply["latency_ms"],
                correct_calls_before=sum((expected & original_calls).values()),
                correct_calls_after=sum((expected & gated_calls).values()),
                expected_calls=expected.total(),
                exact_rejections=dict(base["exact_rejections"], raw=base["exact_rejections"]["policy"]))


def main():
    protocol, model, weights, policy, prefix, _, _ = load_frozen()
    devices = {item["device_id"]: item for item in installed_devices(policy)}
    locations = sorted(policy["locations"], key=len, reverse=True)
    rows = []
    for index, (category, text, specs) in enumerate(CASES, 1):
        gold = [parse_operation(spec, devices, locations, policy["capabilities"]) for spec in specs.split(";")]
        valid = sum(op["decision"] == "execute" for op in gold)
        expected = ("VS" if valid else "IS") if len(gold) == 1 else (
            "VM" if valid == len(gold) else "MM" if valid else "IM")
        if expected != category:
            raise ValueError(f"Wrong category for {text}")
        normalized, transformations = normalize(text)
        rows.append(dict(command_id=f"grounding_{index:02d}", category=category, command_text=text,
                         normalized_text=normalized, transformations=transformations, gold=gold))
    OUTPUT.mkdir(parents=True)
    data = OUTPUT / "scenarios.json"
    data.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    predictions = OUTPUT / "predictions.jsonl"
    schedule = [(r["command_id"], "normalized_text", r["normalized_text"]) for r in rows]
    responses = infer(protocol, model, weights, prefix, schedule, predictions)
    outcomes = [assess(row, response, policy, devices) for row, response in zip(rows, responses, strict=True)]
    metrics = summary(outcomes)
    for key in ("correct_calls_before", "correct_calls_after", "expected_calls"):
        metrics[key] = sum(row[key] for row in outcomes)
    metrics["withheld_calls"] = sum(len(row["withheld"]) for row in outcomes)
    metrics["commands_with_withheld_calls"] = sum(bool(row["withheld"]) for row in outcomes)
    replay_path = OUTPUT / "replay.json"
    replay_path.write_text(json.dumps(outcomes, indent=2) + "\n", encoding="utf-8")
    result = {
        "scope": "exploratory_new_development_scenarios", "model": model,
        "baseline": "normalization plus deterministic device policy",
        "intervention": "add conservative clause evidence; unsupported proposals abstain via clarification",
        "model_calls": len(responses), "metrics": metrics,
        "categories": dict(Counter(row["category"] for row in rows)),
        "scenarios_sha256": digest(data), "predictions_sha256": digest(predictions),
        "replay_sha256": digest(replay_path), "weights_sha256": digest(weights),
        "grounder_sha256": digest(OUTPUT.parents[3] / "src/homebench_grounding.py"),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
