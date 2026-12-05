"""Build the 5,500-command v1.1 controlled synthetic benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v1_synthetic_dataset import (  # noqa: E402
    CODE_MIXING, SCENARIOS, ALLOCATION, SCHEMA, VARIATIONS, surface,
)
from scripts.validate_v1_dataset import validate_file  # noqa: E402

OUTPUT_DIR = ROOT / "data" / "v1_1"
OUTPUT = OUTPUT_DIR / "synthetic_commands_v1_1_candidate.csv"
MANIFEST = OUTPUT_DIR / "synthetic_commands_v1_1_candidate_manifest.json"

EXTRA_VARIATIONS = (
    "courteous_suffix", "conversational_request", "modal_question",
    "discourse_marker", "spoken_emphasis",
)
EXTRA_CODE_MIXING = (
    "roman_urdu_english", "roman_urdu_english", "roman_urdu_english",
    "roman_urdu_only", "roman_urdu_english",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extra_surface(row: dict[str, str], extra: int) -> str:
    # Start from deterministic existing forms so labels remain identical, then
    # introduce common request/discourse constructions rather than new intents.
    bases = (surface(row, 0), surface(row, 1), surface(row, 2), surface(row, 3), surface(row, 5))
    base = bases[extra]
    forms = (
        f"meherbani karke {base}, shukriya",
        f"suno zara, {base}",
        f"kya aap {base} ge",
        f"acha, {base} na",
        f"bas {base}, theek hai",
    )
    return " ".join(forms[extra].split())


def build(output: Path = OUTPUT, manifest_path: Path = MANIFEST) -> dict:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    with SCENARIOS.open(encoding="utf-8", newline="") as handle:
        scenarios = list(csv.DictReader(handle))
    allocation = json.loads(ALLOCATION.read_text(encoding="utf-8"))
    splits = {row["scenario_id"]: row["cohort"] for row in allocation["groups"]}
    if len(scenarios) != 500 or len(splits) != 500:
        raise ValueError("Expected 500 scenarios and allocations")

    rows = []
    for scenario in scenarios:
        validity = scenario["validity_target"]
        ambiguity = "none"
        if validity == "ambiguous":
            ambiguity = ("missing_location" if not scenario["location"] and scenario["action"]
                         else "missing_action" if scenario["location"] and not scenario["action"]
                         else "unclear_reference")
        texts = [surface(scenario, i) for i in range(6)] + [extra_surface(scenario, i) for i in range(5)]
        variations = list(VARIATIONS) + list(EXTRA_VARIATIONS)
        mixing = list(CODE_MIXING) + list(EXTRA_CODE_MIXING)
        for variant, (text, variation, code_mix) in enumerate(zip(texts, variations, mixing, strict=True), 1):
            rows.append({
                "command_id": f"v1_1_cmd_{len(rows) + 1:05d}", "command_text": text,
                "participant_id": "", "scenario_id": scenario["scenario_id"],
                "semantic_group_id": scenario["semantic_group_id"],
                "source_type": "controlled_variant" if validity in {"valid", "ambiguous"} else "synthetic_safety_control",
                "source_lineage": f"synthetic_v1_1_{scenario['semantic_group_id']}",
                "device_type": scenario["device_type"], "device_id": scenario["device_id"],
                "location": scenario["location"], "action": scenario["action"],
                "parameter_name": scenario["parameter_name"], "parameter_value": scenario["parameter_value"],
                "validity": validity, "ambiguity_type": ambiguity,
                "expected_response": scenario["expected_response"], "variation_type": variation,
                "code_mixing": code_mix, "annotator_1_decision": "accept",
                "annotator_2_decision": "accept", "adjudication_status": "not_required",
                "split": splits[scenario["scenario_id"]],
            })

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema["columns"])
        writer.writeheader(); writer.writerows(rows)
    errors = validate_file(output, require_adjudicated=True)
    if errors:
        output.unlink(missing_ok=True)
        raise ValueError("Generated dataset failed validation: " + "; ".join(errors[:10]))
    manifest = {
        "dataset_version": "1.1", "status": "synthetic_candidate_not_test_authorized",
        "commands": len(rows), "semantic_groups": 500, "variants_per_group": 11,
        "source_claim": "researcher-authored controlled synthetic benchmark",
        "real_participant_commands": 0, "human_participant_claims_allowed": False,
        "split_counts": {s: sum(r["split"] == s for r in rows) for s in ("train", "validation", "test")},
        "validity_counts": {v: sum(r["validity"] == v for r in rows)
                            for v in sorted({r["validity"] for r in rows})},
        "input_sha256": {"scenarios": digest(SCENARIOS), "allocation": digest(ALLOCATION),
                         "schema": digest(SCHEMA)},
        "test_locked": True, "model_training_authorized": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = build()
    print(f"Built {result['commands']} commands in {result['semantic_groups']} groups; test remains locked.")
