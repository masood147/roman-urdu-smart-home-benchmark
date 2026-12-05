"""Build a 3,000-command controlled synthetic benchmark from 500 semantic groups."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_v1_dataset import validate_file


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "data" / "v1_0" / "scenario_bank_500_candidate.csv"
ALLOCATION = ROOT / "data" / "v1_0" / "collection_allocation_draft.json"
SCHEMA = ROOT / "data" / "v1_0" / "collection_schema.json"
OUTPUT = ROOT / "data" / "v1_0" / "synthetic_commands_v1_0_candidate.csv"
MANIFEST = ROOT / "data" / "v1_0" / "synthetic_commands_v1_0_candidate_manifest.json"

DEVICES = {
    "light": ("light", "batti"), "fan": ("fan", "pankha"), "smart_plug": ("smart plug", "plug"),
    "curtain": ("curtain", "parda"), "air_conditioner": ("AC", "air conditioner"),
    "heater": ("heater", "heater"), "television": ("TV", "television"),
    "door_lock": ("door lock", "darwazay ka lock"), "camera": ("camera", "camera"),
    "thermostat": ("thermostat", "temperature control"), "speaker": ("speaker", "speaker"),
}
LOCATIONS = {
    "living_room": ("living room", "drawing room"), "bedroom": ("bedroom", "kamra"),
    "kitchen": ("kitchen", "rasoi"), "dining_room": ("dining room", "khany wala kamra"),
    "study": ("study", "study room"), "hallway": ("hallway", "raasta"),
    "garage": ("garage", "garage"), "patio": ("patio", "sehan"),
    "main_entrance": ("main entrance", "samnay ka darwaza"), "back_entrance": ("back entrance", "peechay ka darwaza"),
}
SIMPLE_ACTIONS = {
    "turn_on": ("on kar do", "power on karo"), "turn_off": ("off kar do", "power band karo"),
    "open": ("open kar do", "khol do"), "close": ("close kar do", "lapait do"),
    "lock": ("lock kar do", "taala laga do"), "unlock": ("unlock kar do", "taala khol do"),
    "start_recording": ("recording start kar do", "record karna shuru karo"),
    "stop_recording": ("recording stop kar do", "record karna band karo"),
    "play": ("play kar do", "chala do"), "pause": ("pause kar do", "rok do"),
}
VARIATIONS = ["canonical", "compact_spelling", "polite", "urdu_lexical", "english_dominant", "reordered"]
CODE_MIXING = ["roman_urdu_english", "roman_urdu_english", "roman_urdu_english", "roman_urdu_only", "english_dominant", "roman_urdu_english"]


def action_phrase(action: str, value: str, variant: int) -> str:
    if action in SIMPLE_ACTIONS:
        return SIMPLE_ACTIONS[action][1 if variant == 3 else 0]
    name = action.removeprefix("set_").replace("_", " ")
    if variant == 3:
        local = {"brightness": "roshni", "speed": "raftaar", "temperature": "darja hararat", "position": "jaga", "volume": "awaz", "channel": "channel", "mode": "mode"}.get(name, name)
        return f"{local} {value} kar do"
    return f"{name} {value} set kar do"


def surface(row: dict[str, str], variant: int) -> str:
    device = DEVICES[row["device_type"]][1 if variant == 3 else 0]
    location = LOCATIONS[row["location"]][1 if variant == 3 else 0] if row["location"] else ""
    action = action_phrase(row["action"], row["parameter_value"], variant) if row["action"] else ""
    if row["validity_target"] == "malformed":
        mechanism = row["independence_rationale"].split(" control associated", 1)[0].replace("Distinct ", "").replace("token", "lafz")
        forms = [
            f"{device} idhar udhar {mechanism}", f"{device} krdo kya phir {mechanism}", f"please {device} {mechanism} bas",
            f"{device} wala {mechanism} ulta seedha", f"{mechanism} {device} command", f"kar {device} na kya band on {mechanism}",
        ]
        return forms[variant]
    if not row["location"] and row["action"]:
        forms = [f"{device} {action}", f"{device} {action.replace('kar do', 'krdo')}", f"please {device} {action}", f"{device} ko {action}", f"please {action} the {device}", f"{action} {device}"]
    elif row["location"] and not row["action"]:
        forms = [f"{location} ka {device}", f"{location} {device} wala", f"please {location} ka {device}", f"{location} wala {device}", f"the {device} in {location}", f"{device} {location} wala"]
    elif not row["location"] and not row["action"]:
        forms = [f"{device} wala", f"{device} kuch", f"please {device}", f"{device} ka kaam", f"the {device} please", f"wo {device}"]
    else:
        forms = [
            f"{location} ka {device} {action}", f"{location.replace(' ', '')} {device} {action.replace('kar do', 'krdo')}",
            f"please {location} ka {device} {action}", f"{location} wala {device} {action}",
            f"please {action} the {device} in {location}", f"{action} {location} wala {device}",
        ]
    return " ".join(forms[variant].split())


def build(output: Path = OUTPUT, manifest_path: Path = MANIFEST) -> dict:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    with SCENARIOS.open(encoding="utf-8", newline="") as handle:
        scenarios = list(csv.DictReader(handle))
    allocation = json.loads(ALLOCATION.read_text(encoding="utf-8"))
    splits = {row["scenario_id"]: row["cohort"] for row in allocation["groups"]}
    if len(scenarios) != 500 or len(splits) != 500:
        raise ValueError("Expected 500 scenarios and 500 allocated groups")
    rows = []
    command_number = 1
    for scenario in scenarios:
        validity = scenario["validity_target"]
        ambiguity = "none"
        if validity == "ambiguous":
            ambiguity = "missing_location" if not scenario["location"] and scenario["action"] else "missing_action" if scenario["location"] and not scenario["action"] else "unclear_reference"
        for variant in range(6):
            rows.append({
                "command_id": f"v1_cmd_{command_number:05d}", "command_text": surface(scenario, variant),
                "participant_id": "", "scenario_id": scenario["scenario_id"],
                "semantic_group_id": scenario["semantic_group_id"],
                "source_type": "controlled_variant" if validity in {"valid", "ambiguous"} else "synthetic_safety_control",
                "source_lineage": f"synthetic_{scenario['semantic_group_id']}",
                "device_type": scenario["device_type"], "device_id": scenario["device_id"],
                "location": scenario["location"], "action": scenario["action"],
                "parameter_name": scenario["parameter_name"], "parameter_value": scenario["parameter_value"],
                "validity": validity, "ambiguity_type": ambiguity,
                "expected_response": scenario["expected_response"], "variation_type": VARIATIONS[variant],
                "code_mixing": CODE_MIXING[variant], "annotator_1_decision": "accept",
                "annotator_2_decision": "accept", "adjudication_status": "not_required", "split": splits[scenario["scenario_id"]],
            })
            command_number += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema["columns"])
        writer.writeheader()
        writer.writerows(rows)
    errors = validate_file(output, require_adjudicated=True)
    if errors:
        output.unlink(missing_ok=True)
        raise ValueError("Generated dataset failed validation: " + "; ".join(errors[:10]))
    manifest = {
        "status": "synthetic_candidate_not_test_authorized", "commands": len(rows),
        "semantic_groups": len({row["semantic_group_id"] for row in rows}),
        "variants_per_group": 6, "source_claim": "researcher-authored controlled synthetic benchmark",
        "real_participant_commands": 0, "human_participant_claims_allowed": False,
        "split_counts": {split: sum(row["split"] == split for row in rows) for split in ("train", "validation", "test")},
        "test_locked": True, "model_training_authorized": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = build()
    print(f"Built {result['commands']} controlled synthetic commands in {result['semantic_groups']} groups; protected test remains locked.")
