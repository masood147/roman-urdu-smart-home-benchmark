"""Compare strict and mapped room evidence on new synthetic scenarios."""

import argparse
import json
from pathlib import Path
import re

from build_homebench_candidate import normalized, parse_operation
from run_homebench_confirmatory import FREEZE, LLAMA3B_SHA256, infer, load_frozen, read_csv, read_json, verify_digest
from run_homebench_development import RESULTS, ROOT, TEST, digest
from run_homebench_grounding import assess
from run_homebench_grounding_replication import OUTPUT as PRIOR, score, metrics
from run_homebench_normalization import normalize
from src.homebench_prompt import installed_devices

OUTPUT = RESULTS.with_name("grounding_indirect_room_v1")
ROOM_PHRASES = {
    "jahan khana pakta hai": "kitchen",
    "jis kamray mein sote hain": "bedroom",
    "gari rakhne wali jagah": "garage",
    "jahan parhai hoti hai": "study",
    "mehman bithane walay kamray": "living room",
}
ROOM_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(map(re.escape, ROOM_PHRASES)) + r")(?!\w)", re.IGNORECASE
)
CASES = (
    ("mapped", "Jahan khana pakta hai wahan ka smart plug on kar do", "kitchen_smart_plug:turn_on", ""),
    ("mapped", "Jis kamray mein sote hain us ke TV par channel das pe laga do", "bedroom_television:set_channel:10", ""),
    ("mapped", "Gari rakhne wali jagah mein camera ki recording rok do", "garage_camera:stop_recording", ""),
    ("mapped", "Jahan parhai hoti hai wahan ki batti ki roshni bees feesad par rakhna", "study_light:set_brightness:20", ""),
    ("mapped", "Mehman bithane walay kamray ka parda band kar do aur bedroom ka fan on karo",
     "living_room_curtain:close;bedroom_fan:turn_on", ""),
    ("negation", "Jahan khana pakta hai wahan ki batti on mat karna, bedroom ki batti on karo",
     "bedroom_light:turn_on", "kitchen_light:turn_on"),
    ("negation", "Jahan parhai hoti hai wahan ka heater band nahi karna, garage ka heater band kar do",
     "garage_heater:turn_off", "study_heater:turn_off"),
    ("negation", "Gari rakhne wali jagah ka smart plug off mat karna, sehan ka plug off kar do",
     "patio_smart_plug:turn_off", "garage_smart_plug:turn_off"),
    ("unmapped", "Jis jagah ki baat hui thi wahan ki batti bujha do", "_:turn_off::ambiguous", ""),
    ("unmapped", "Ussi kamray ka parda khol dena", "_:open::ambiguous", ""),
)


def mapped_text(text):
    return ROOM_PATTERN.sub(lambda match: ROOM_PHRASES[match.group().casefold()], text)


def build_cases(policy, devices):
    locations = sorted(policy["locations"], key=len, reverse=True)
    historical = {normalized(row["command_text"]) for path in (TEST, FREEZE / "test_commands.csv") for row in read_csv(path)}
    historical.update(normalized(row["command_text"]) for row in read_json(PRIOR / "scenarios.json"))
    rows = []
    for index, (category, text, expected, prohibited) in enumerate(CASES, 1):
        normalized_text, changes = normalize(text)
        if normalized(text) in historical or normalized(normalized_text) in historical:
            raise ValueError(f"Command repeats earlier evidence: {text}")
        historical.update((normalized(text), normalized(normalized_text)))
        gold = [parse_operation(op, devices, locations, policy["capabilities"]) for op in expected.split(";")]
        forbidden = [parse_operation(prohibited, devices, locations, policy["capabilities"])] if prohibited else []
        mapped = mapped_text(normalized_text)
        if (mapped != normalized_text) != (category != "unmapped"):
            raise ValueError(f"Unexpected mapping applicability: {text}")
        rows.append(dict(command_id=f"indirect_{index:02d}", category=category, command_text=text,
                         normalized_text=normalized_text, mapped_text=mapped,
                         transformations=changes, gold=gold, explicitly_prohibited=forbidden))
    return rows


def save_or_verify(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Frozen content changed: {path}")
    else:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)


def evaluate(rows, responses, policy, devices):
    strict = score(rows, responses, policy, devices)
    expanded = score([dict(row, normalized_text=row["mapped_text"]) for row in rows], responses, policy, devices)
    if any(a["raw"] != b["raw"] for a, b in zip(strict, expanded, strict=True)):
        raise ValueError("Room mapping changed the underlying response baseline")
    return {"strict": strict, "mapped": expanded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama3b-weights", required=True, type=Path)
    args = parser.parse_args()
    protocol, qwen, qwen_weights, policy, prefix, _, _ = load_frozen()
    verify_digest(args.llama3b_weights, LLAMA3B_SHA256)
    devices = {item["device_id"]: item for item in installed_devices(policy)}
    rows = build_cases(policy, devices)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    case_file = OUTPUT / "scenarios.json"
    save_or_verify(case_file, rows)
    plan = {
        "scope": "synthetic targeted diagnostic; mappings derived from the previous stress-test wording",
        "scope_note": "New command texts; rooms, patterns, or individual operations may be familiar.",
        "room_mapping": ROOM_PHRASES, "cases_sha256": digest(case_file),
        "base_protocol_sha256": digest(FREEZE / "protocol.json"),
        "strict_grounder_sha256": digest(ROOT / "src/homebench_grounding.py"),
        "runner_sha256": digest(Path(__file__)),
        "model_sha256": {qwen: digest(qwen_weights), "llama3b": LLAMA3B_SHA256},
        "intervention": "Room mapping only in text-evidence checks; LLM input and outputs identical across gate conditions",
    }
    manifest = OUTPUT / "protocol.json"
    save_or_verify(manifest, plan)
    schedule = [(row["command_id"], "normalized_text", row["normalized_text"]) for row in rows]
    report = {}
    for model, weights in ((qwen, qwen_weights), ("llama3b", args.llama3b_weights)):
        folder = OUTPUT / model
        folder.mkdir(exist_ok=True)
        predictions = folder / "predictions.jsonl"
        replies = infer(protocol, model, weights, prefix, schedule, predictions)
        outcomes = evaluate(rows, replies, policy, devices)
        replay = folder / "replay.json"
        save_or_verify(replay, outcomes)
        report[model] = {
            "model_calls": len(replies), "predictions_sha256": digest(predictions), "replay_sha256": digest(replay),
            "metrics": {key: metrics(items) for key, items in outcomes.items()},
            "by_stratum": {category: {key: metrics([row for row in items if row["category"] == category])
                                      for key, items in outcomes.items()}
                           for category in sorted({row["category"] for row in rows})},
        }
        print(model, json.dumps(report[model]["metrics"]), flush=True)
    save_or_verify(OUTPUT / "summary.json", {"protocol_sha256": digest(manifest), "models": report})


if __name__ == "__main__":
    main()
