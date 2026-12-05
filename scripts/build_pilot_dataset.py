"""Build the version 0.2 controlled synthetic pilot dataset.

The original 30 approved rows are loaded from the immutable v0.1 snapshot.
Every additional example below is explicitly authored and grouped with its
canonical request so that spelling/paraphrase variants cannot cross splits.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "data" / "versions" / "pilot_commands_v0_1.csv"
OUTPUT = PROJECT_ROOT / "data" / "pilot_commands.csv"
MANIFEST = PROJECT_ROOT / "data" / "split_manifest.json"
PROFILE = PROJECT_ROOT / "data" / "dataset_profile.json"

COLUMNS = [
    "command_id", "command_text", "canonical_intent", "device", "action",
    "parameter_name", "parameter_value", "validity", "ambiguity_type",
    "expected_response", "expected_state", "variation_group_id",
    "variation_type", "source_type", "split",
]

ORIGINAL_VARIATION_TYPES = {
    "cmd_001": "canonical", "cmd_002": "word_join", "cmd_003": "word_join",
    "cmd_004": "canonical", "cmd_005": "vowel_omission",
    "cmd_006": "canonical", "cmd_007": "vowel_omission",
    "cmd_008": "canonical", "cmd_009": "vowel_omission",
    "cmd_010": "canonical", "cmd_011": "word_join",
    "cmd_012": "canonical", "cmd_013": "word_join",
    "cmd_014": "canonical", "cmd_015": "word_join",
    "cmd_016": "canonical", "cmd_017": "paraphrase",
    "cmd_018": "canonical", "cmd_019": "vague_verb",
    "cmd_020": "vague_verb", "cmd_021": "token_deletion",
    "cmd_022": "token_deletion", "cmd_023": "canonical",
    "cmd_024": "lexical_variant", "cmd_025": "canonical",
    "cmd_026": "canonical", "cmd_027": "canonical",
    "cmd_028": "canonical", "cmd_029": "lexical_variant",
    "cmd_030": "malformed_noise",
}


def state(**changes: object) -> str:
    return json.dumps(changes, ensure_ascii=False, separators=(",", ":"))


def row(
    command_text: str,
    intent: str,
    device: str,
    action: str,
    validity: str,
    response: str,
    group: str,
    variation: str,
    split: str,
    *,
    parameter_name: str = "",
    parameter_value: str = "",
    ambiguity_type: str = "none",
    expected_state: str = "{}",
) -> dict[str, str]:
    return {
        "command_text": command_text,
        "canonical_intent": intent,
        "device": device,
        "action": action,
        "parameter_name": parameter_name,
        "parameter_value": parameter_value,
        "validity": validity,
        "ambiguity_type": ambiguity_type,
        "expected_response": response,
        "expected_state": expected_state,
        "variation_group_id": group,
        "variation_type": variation,
        "source_type": "synthetic_manual",
        "split": split,
    }


def valid(
    text: str, device: str, action: str, group: str, variation: str, split: str,
    *, parameter_name: str = "", parameter_value: str = "", expected_state: str,
) -> dict[str, str]:
    return row(
        text, action, device, action, "valid", "execute", group, variation, split,
        parameter_name=parameter_name, parameter_value=parameter_value,
        expected_state=expected_state,
    )


def invalid(
    text: str, device: str, action: str, validity: str, group: str,
    variation: str, split: str, *, parameter_name: str = "",
    parameter_value: str = "",
) -> dict[str, str]:
    return row(
        text, "invalid", device, action, validity, "reject", group, variation,
        split, parameter_name=parameter_name, parameter_value=parameter_value,
    )


def ambiguous(
    text: str, device: str, action: str, ambiguity_type: str, group: str,
    variation: str, split: str, *, parameter_name: str = "",
    parameter_value: str = "",
) -> dict[str, str]:
    return row(
        text, "ambiguous", device, action, "ambiguous", "clarify", group,
        variation, split, parameter_name=parameter_name,
        parameter_value=parameter_value, ambiguity_type=ambiguity_type,
    )


ADDITIONAL_ROWS = [
    # Existing valid variation groups: new spellings/paraphrases remain in the approved split.
    valid("light ko on kar do", "light", "turn_on", "vg_001", "paraphrase", "train", expected_state=state(power="on")),
    valid("light ko on krdo", "light", "turn_on", "vg_001", "word_join", "train", expected_state=state(power="on")),
    valid("lite on kar do", "light", "turn_on", "vg_001", "vowel_omission", "train", expected_state=state(power="on")),
    valid("light on kro", "light", "turn_on", "vg_001", "abbreviation", "train", expected_state=state(power="on")),
    valid("please light on kar dein", "light", "turn_on", "vg_001", "politeness", "train", expected_state=state(power="on")),

    valid("light off kar do", "light", "turn_off", "vg_002", "code_mixed", "train", expected_state=state(power="off")),
    valid("light off krdo", "light", "turn_off", "vg_002", "word_join", "train", expected_state=state(power="off")),
    valid("lite band kar do", "light", "turn_off", "vg_002", "vowel_omission", "train", expected_state=state(power="off")),
    valid("light ko bnd kro", "light", "turn_off", "vg_002", "abbreviation", "train", expected_state=state(power="off")),
    valid("please light band kar dein", "light", "turn_off", "vg_002", "politeness", "train", expected_state=state(power="off")),

    valid("fan on kar do", "fan", "turn_on", "vg_003", "code_mixed", "validation", expected_state=state(power="on")),
    valid("fan on krdo", "fan", "turn_on", "vg_003", "word_join", "validation", expected_state=state(power="on")),
    valid("pankha chala do", "fan", "turn_on", "vg_003", "lexical_variant", "validation", expected_state=state(power="on")),
    valid("fan chalao", "fan", "turn_on", "vg_003", "paraphrase", "validation", expected_state=state(power="on")),

    valid("fan off kar do", "fan", "turn_off", "vg_004", "code_mixed", "train", expected_state=state(power="off")),
    valid("fan off krdo", "fan", "turn_off", "vg_004", "word_join", "train", expected_state=state(power="off")),
    valid("pankha band kar do", "fan", "turn_off", "vg_004", "lexical_variant", "train", expected_state=state(power="off")),
    valid("fan bnd kro", "fan", "turn_off", "vg_004", "abbreviation", "train", expected_state=state(power="off")),
    valid("please fan band kar dein", "fan", "turn_off", "vg_004", "politeness", "train", expected_state=state(power="off")),

    valid("light brightness seventy kar do", "light", "set_brightness", "vg_005", "numeric_word", "test", parameter_name="brightness", parameter_value="70", expected_state=state(brightness=70)),
    valid("lite brightness 70 krdo", "light", "set_brightness", "vg_005", "word_join", "test", parameter_name="brightness", parameter_value="70", expected_state=state(brightness=70)),

    valid("fan speed three kar do", "fan", "set_speed", "vg_006", "numeric_word", "train", parameter_name="speed", parameter_value="3", expected_state=state(speed=3)),
    valid("fan speed 3 kro", "fan", "set_speed", "vg_006", "abbreviation", "train", parameter_name="speed", parameter_value="3", expected_state=state(speed=3)),

    valid("kitchen ka plug on kar do", "smart_plug", "turn_on", "vg_007", "paraphrase", "validation", expected_state=state(power="on")),
    valid("kitchen smart plug on krdo", "smart_plug", "turn_on", "vg_007", "word_join", "validation", expected_state=state(power="on")),
    valid("plug chala do", "smart_plug", "turn_on", "vg_007", "lexical_variant", "validation", expected_state=state(power="on")),
    valid("please kitchen plug on kar dein", "smart_plug", "turn_on", "vg_007", "politeness", "validation", expected_state=state(power="on")),

    valid("drawing room curtain open kar do", "curtain", "open", "vg_008", "code_mixed", "test", expected_state=state(position="open")),
    valid("drawing room curtain khol do", "curtain", "open", "vg_008", "word_join", "test", expected_state=state(position="open")),

    valid("curtain close kar do", "curtain", "close", "vg_009", "code_mixed", "train", expected_state=state(position="closed")),
    valid("curtain bnd krdo", "curtain", "close", "vg_009", "word_join", "train", expected_state=state(position="closed")),
    valid("parda band kar do", "curtain", "close", "vg_009", "lexical_variant", "train", expected_state=state(position="closed")),
    valid("please curtain band kar dein", "curtain", "close", "vg_009", "politeness", "train", expected_state=state(position="closed")),

    # New valid canonical requests and boundary values.
    valid("light brightness 20 kar do", "light", "set_brightness", "vg_021", "canonical", "train", parameter_name="brightness", parameter_value="20", expected_state=state(brightness=20)),
    valid("light ki brightness 20 krdo", "light", "set_brightness", "vg_021", "word_join", "train", parameter_name="brightness", parameter_value="20", expected_state=state(brightness=20)),
    valid("lite brightness twenty kro", "light", "set_brightness", "vg_021", "numeric_word", "train", parameter_name="brightness", parameter_value="20", expected_state=state(brightness=20)),

    valid("light brightness 90 kar do", "light", "set_brightness", "vg_022", "canonical", "validation", parameter_name="brightness", parameter_value="90", expected_state=state(brightness=90)),
    valid("light ki brightness 90 krdo", "light", "set_brightness", "vg_022", "word_join", "validation", parameter_name="brightness", parameter_value="90", expected_state=state(brightness=90)),
    valid("lite brightness ninety kro", "light", "set_brightness", "vg_022", "numeric_word", "validation", parameter_name="brightness", parameter_value="90", expected_state=state(brightness=90)),

    valid("fan speed 2 kar do", "fan", "set_speed", "vg_023", "canonical", "train", parameter_name="speed", parameter_value="2", expected_state=state(speed=2)),
    valid("fan ki speed 2 krdo", "fan", "set_speed", "vg_023", "word_join", "train", parameter_name="speed", parameter_value="2", expected_state=state(speed=2)),
    valid("pankha speed two kro", "fan", "set_speed", "vg_023", "numeric_word", "train", parameter_name="speed", parameter_value="2", expected_state=state(speed=2)),

    valid("fan speed 1 kar do", "fan", "set_speed", "vg_024", "canonical", "train", parameter_name="speed", parameter_value="1", expected_state=state(speed=1)),
    valid("fan ki speed 1 krdo", "fan", "set_speed", "vg_024", "word_join", "train", parameter_name="speed", parameter_value="1", expected_state=state(speed=1)),
    valid("pankha speed one kro", "fan", "set_speed", "vg_024", "numeric_word", "train", parameter_name="speed", parameter_value="1", expected_state=state(speed=1)),

    valid("kitchen plug off kar do", "smart_plug", "turn_off", "vg_025", "canonical", "train", expected_state=state(power="off")),
    valid("kitchen plug off krdo", "smart_plug", "turn_off", "vg_025", "word_join", "train", expected_state=state(power="off")),
    valid("kitchen ka plug band kro", "smart_plug", "turn_off", "vg_025", "paraphrase", "train", expected_state=state(power="off")),

    valid("light brightness 0 kar do", "light", "set_brightness", "vg_026", "canonical", "train", parameter_name="brightness", parameter_value="0", expected_state=state(brightness=0)),
    valid("light ki brightness zero krdo", "light", "set_brightness", "vg_026", "numeric_word", "train", parameter_name="brightness", parameter_value="0", expected_state=state(brightness=0)),
    valid("lite brightness 0 kro", "light", "set_brightness", "vg_026", "abbreviation", "train", parameter_name="brightness", parameter_value="0", expected_state=state(brightness=0)),

    valid("light brightness 100 kar do", "light", "set_brightness", "vg_027", "canonical", "train", parameter_name="brightness", parameter_value="100", expected_state=state(brightness=100)),
    valid("light ki brightness hundred krdo", "light", "set_brightness", "vg_027", "numeric_word", "train", parameter_name="brightness", parameter_value="100", expected_state=state(brightness=100)),
    valid("lite brightness 100 kro", "light", "set_brightness", "vg_027", "abbreviation", "train", parameter_name="brightness", parameter_value="100", expected_state=state(brightness=100)),

    # Ambiguous requests: clarification, not rejection.
    ambiguous("light ko change karo", "light", "", "unclear_action", "vg_010", "vague_verb", "test"),
    ambiguous("lite adjust krdo", "light", "", "unclear_action", "vg_010", "vowel_omission", "test"),
    ambiguous("fan change kar do", "fan", "", "unclear_action", "vg_011", "vague_verb", "validation"),
    ambiguous("pankha adjust kro", "fan", "", "unclear_action", "vg_011", "lexical_variant", "validation"),
    ambiguous("off kar do", "", "turn_off", "missing_device", "vg_033", "token_deletion", "train"),
    ambiguous("band krdo", "", "turn_off", "missing_device", "vg_033", "word_join", "train"),
    ambiguous("lite brightness set karo", "light", "set_brightness", "missing_parameter", "vg_013", "vowel_omission", "test", parameter_name="brightness"),
    ambiguous("light dim kar do", "light", "set_brightness", "missing_parameter", "vg_013", "lexical_variant", "test", parameter_name="brightness"),
    ambiguous("curtain adjust kar do", "curtain", "", "unclear_action", "vg_028", "vague_verb", "train"),
    ambiguous("parda change kro", "curtain", "", "unclear_action", "vg_028", "lexical_variant", "train"),
    ambiguous("brightness 50 kar do", "", "set_brightness", "missing_device", "vg_029", "token_deletion", "validation", parameter_name="brightness", parameter_value="50"),
    ambiguous("brightness fifty krdo", "", "set_brightness", "missing_device", "vg_029", "numeric_word", "validation", parameter_name="brightness", parameter_value="50"),

    # Unavailable device requests.
    invalid("AC on krdo", "air_conditioner", "turn_on", "unavailable_device", "vg_014", "word_join", "test"),
    invalid("air conditioner chala do", "air_conditioner", "turn_on", "unavailable_device", "vg_014", "lexical_variant", "test"),
    invalid("please AC on kar dein", "air_conditioner", "turn_on", "unavailable_device", "vg_014", "politeness", "test"),
    invalid("heater on kar do", "heater", "turn_on", "unavailable_device", "vg_030", "canonical", "train"),
    invalid("heater on krdo", "heater", "turn_on", "unavailable_device", "vg_030", "word_join", "train"),
    invalid("room heater chala do", "heater", "turn_on", "unavailable_device", "vg_030", "paraphrase", "train"),

    # Unsupported actions on configured devices.
    invalid("lite temperature 24 krdo", "light", "set_temperature", "unsupported_action", "vg_015", "word_join", "validation", parameter_name="temperature", parameter_value="24"),
    invalid("light ka temperature twenty four karo", "light", "set_temperature", "unsupported_action", "vg_015", "numeric_word", "validation", parameter_name="temperature", parameter_value="24"),
    invalid("smart plug brightness 50 kro", "smart_plug", "set_brightness", "unsupported_action", "vg_016", "abbreviation", "train", parameter_name="brightness", parameter_value="50"),
    invalid("curtain brightness 50 kar do", "curtain", "set_brightness", "unsupported_action", "vg_031", "canonical", "train", parameter_name="brightness", parameter_value="50"),
    invalid("parda brightness 50 krdo", "curtain", "set_brightness", "unsupported_action", "vg_031", "word_join", "train", parameter_name="brightness", parameter_value="50"),
    invalid("curtain ki brightness fifty karo", "curtain", "set_brightness", "unsupported_action", "vg_031", "numeric_word", "train", parameter_name="brightness", parameter_value="50"),

    # Invalid parameter values and types.
    invalid("light brightness one fifty kar do", "light", "set_brightness", "invalid_parameter", "vg_017", "numeric_word", "test", parameter_name="brightness", parameter_value="150"),
    invalid("lite brightness 150 krdo", "light", "set_brightness", "invalid_parameter", "vg_017", "word_join", "test", parameter_name="brightness", parameter_value="150"),
    invalid("fan speed five kar do", "fan", "set_speed", "invalid_parameter", "vg_018", "numeric_word", "validation", parameter_name="speed", parameter_value="5"),
    invalid("pankha speed 5 krdo", "fan", "set_speed", "invalid_parameter", "vg_018", "word_join", "validation", parameter_name="speed", parameter_value="5"),
    invalid("light brightness full kar do", "light", "set_brightness", "invalid_parameter", "vg_034", "lexical_variant", "train", parameter_name="brightness", parameter_value="full"),
    invalid("lite brightness max krdo", "light", "set_brightness", "invalid_parameter", "vg_035", "abbreviation", "train", parameter_name="brightness", parameter_value="max"),
    invalid("light brightness -1 kar do", "light", "set_brightness", "invalid_parameter", "vg_032", "canonical", "train", parameter_name="brightness", parameter_value="-1"),
    invalid("light ki brightness minus one krdo", "light", "set_brightness", "invalid_parameter", "vg_032", "numeric_word", "train", parameter_name="brightness", parameter_value="-1"),
    invalid("lite brightness -1 kro", "light", "set_brightness", "invalid_parameter", "vg_032", "abbreviation", "train", parameter_name="brightness", parameter_value="-1"),

    # Malformed/no defensible device-action interpretation.
    invalid("qwerty", "", "", "malformed", "vg_020", "malformed_noise", "train"),
    invalid("12345", "", "", "malformed", "vg_020", "malformed_noise", "train"),
    invalid("///", "", "", "malformed", "vg_020", "malformed_noise", "train"),
]


def main() -> None:
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        original = list(csv.DictReader(handle))
    if len(original) != 30:
        raise ValueError(f"Expected 30 v0.1 rows, found {len(original)}")

    rows: list[dict[str, str]] = []
    for item in original:
        item = dict(item)
        item["variation_type"] = ORIGINAL_VARIATION_TYPES[item["command_id"]]
        rows.append({column: item.get(column, "") for column in COLUMNS})

    for offset, item in enumerate(ADDITIONAL_ROWS, start=31):
        completed = {"command_id": f"cmd_{offset:03d}", **item}
        rows.append({column: completed.get(column, "") for column in COLUMNS})

    if len(rows) != 120:
        raise ValueError(f"Expected 120 rows, built {len(rows)}")
    if len({item["command_id"] for item in rows}) != len(rows):
        raise ValueError("Duplicate command_id generated")

    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    group_splits: dict[str, set[str]] = defaultdict(set)
    for item in rows:
        group_splits[item["variation_group_id"]].add(item["split"])
    crossing = {group: sorted(splits) for group, splits in group_splits.items() if len(splits) != 1}
    if crossing:
        raise ValueError(f"Groups cross splits: {crossing}")

    manifest_groups: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for group, splits in sorted(group_splits.items()):
        manifest_groups[next(iter(splits))].append(group)
    MANIFEST.write_text(
        json.dumps(
            {
                "dataset_version": "pilot-0.2.0",
                "grouping_key": "variation_group_id",
                "split_policy": "The approved v0.1 group assignments are frozen. New manually authored synthetic variants use group-level splits; no group crosses splits.",
                "groups": manifest_groups,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    profile = {
        "dataset_version": "pilot-0.2.0",
        "row_count": len(rows),
        "variation_group_count": len(group_splits),
        "source_type": dict(sorted(Counter(item["source_type"] for item in rows).items())),
        "split": dict(sorted(Counter(item["split"] for item in rows).items())),
        "validity": dict(sorted(Counter(item["validity"] for item in rows).items())),
        "variation_type": dict(sorted(Counter(item["variation_type"] for item in rows).items())),
    }
    PROFILE.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(f"Built {len(rows)} rows across {len(group_splits)} variation groups.")


if __name__ == "__main__":
    main()

