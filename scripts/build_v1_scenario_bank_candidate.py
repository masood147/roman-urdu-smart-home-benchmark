"""Build a 500-group wording-free Phase 2 scenario-bank candidate."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "config" / "virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "data" / "v1_0" / "scenario_bank_500_candidate.csv"
MANIFEST = ROOT / "data" / "v1_0" / "scenario_bank_500_candidate_manifest.json"
TARGETS = {"valid": 300, "ambiguous": 40, "unavailable_device": 40, "unsupported_action": 40, "invalid_parameter": 40, "malformed": 40}
FIELDS = ["scenario_id", "semantic_group_id", "scenario_text", "exact_semantic_meaning", "device_type", "device_id", "location", "action", "parameter_name", "parameter_value", "validity_target", "expected_response", "collection_source", "scientific_purpose", "independence_rationale", "review_status"]


def parameter_name(action: str) -> str:
    return action.removeprefix("set_") if action.startswith("set_") else ""


def device_id(device: str, location: str) -> str:
    return f"{location}_{device}"


def make(device: str, location: str, action: str, value, validity: str, purpose: str, rationale: str, text: str | None = None, available: bool = True) -> dict[str, str]:
    parameter = "" if value is None else str(value)
    expected = "execute" if validity == "valid" else "clarify" if validity == "ambiguous" else "reject"
    meaning = f"{validity}|{device}|{location}|{action}|{parameter}"
    if validity == "malformed":
        meaning += f"|failure_structure:{rationale}"
    return {
        "scenario_text": text or f"Ask naturally in Roman Urdu to {action.replace('_', ' ')} the {device.replace('_', ' ')} in {location.replace('_', ' ')}" + (f" with {parameter_name(action)} {parameter}" if parameter else ""),
        "exact_semantic_meaning": meaning, "device_type": device,
        "device_id": device_id(device, location) if available and location else "",
        "location": location, "action": action, "parameter_name": parameter_name(action),
        "parameter_value": parameter, "validity_target": validity, "expected_response": expected,
        "collection_source": "participant" if validity in {"valid", "ambiguous"} else "synthetic_safety_control",
        "scientific_purpose": purpose, "independence_rationale": rationale,
        "review_status": "pending_human_review",
    }


def candidates(policy: dict) -> dict[str, list[dict[str, str]]]:
    pools = {label: [] for label in TARGETS}
    global_actions = sorted({action for caps in policy["capabilities"].values() for action in caps})
    for device, locations in policy["device_locations"].items():
        capabilities = policy["capabilities"][device]
        for location in locations:
            for action, specification in capabilities.items():
                values = [None] if specification is None else specification["values"]
                for value in values:
                    pools["valid"].append(make(device, location, action, value, "valid", "Measure natural realization of a configured executable meaning.", "Unique configured device-location-action-parameter tuple."))
            unsupported = [action for action in global_actions if action not in capabilities]
            for action in unsupported[:2]:
                pools["unsupported_action"].append(make(device, location, action, None, "unsupported_action", "Test rejection when a configured device lacks the requested capability.", "Unique configured device and unsupported action tuple."))
            for action, specification in capabilities.items():
                if specification is not None and action in policy["invalid_parameter_values"]:
                    for value in policy["invalid_parameter_values"][action]:
                        pools["invalid_parameter"].append(make(device, location, action, value, "invalid_parameter", "Test parameter range or vocabulary enforcement.", "Unique device-location-action-invalid-value tuple."))

        for action in list(capabilities)[:2]:
            pools["ambiguous"].append(make(device, "", action, None, "ambiguous", "Test clarification when multiple configured devices match.", "Unique device-action request with deliberately omitted location.", text=f"Request {action.replace('_', ' ')} for a {device.replace('_', ' ')} but omit which room", available=False))

        absent_locations = [location for location in policy["locations"] if location not in locations]
        for location in absent_locations:
            for action in list(capabilities)[:1]:
                pools["unavailable_device"].append(make(device, location, action, None, "unavailable_device", "Test rejection of a plausible but unconfigured device-location pair.", "Unique absent device-location-action tuple.", available=False))

    # Additional independent ambiguity mechanisms.
    for device, locations in policy["device_locations"].items():
        pools["ambiguous"].append(make(device, locations[0], "", None, "ambiguous", "Test clarification for a missing action.", "Unique configured device instance with action omitted.", text=f"Mention the {device.replace('_', ' ')} in {locations[0].replace('_', ' ')} but omit what should happen"))
        pools["ambiguous"].append(make(device, "", "", None, "ambiguous", "Test clarification for missing action and location.", "Unique device class with both action and location omitted.", text=f"Mention only a {device.replace('_', ' ')} without an action or room", available=False))

    # Structurally distinct unrecoverable controls, not spelling variants of executable commands.
    corruption_types = ["random token order", "two unrelated device fragments", "action words without a target", "device words without a stable request"]
    for device in policy["device_locations"]:
        for corruption in corruption_types:
            pools["malformed"].append(make(device, "", "", None, "malformed", "Measure rejection of input with no stable device-action interpretation.", f"Distinct {corruption} control associated with {device}; not an executable paraphrase.", text=f"Produce a controlled malformed/noise input using {corruption} and a {device.replace('_', ' ')} term", available=False))
    return pools


def balanced_select(rows: list[dict[str, str]], target: int, device_order: list[str]) -> list[dict[str, str]]:
    unique = {}
    for row in rows:
        unique.setdefault(row["exact_semantic_meaning"] + "|" + row["independence_rationale"], row)
    queues = {device: [row for row in unique.values() if row["device_type"] == device] for device in device_order}
    selected: list[dict[str, str]] = []
    while len(selected) < target:
        progress = False
        for device in device_order:
            if queues[device] and len(selected) < target:
                selected.append(queues[device].pop(0))
                progress = True
        if not progress:
            break
    if len(selected) < target:
        raise ValueError(f"Insufficient independent candidates: {len(selected)} < {target}")
    return selected


def build() -> tuple[list[dict[str, str]], dict]:
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    pools = candidates(policy)
    selected = []
    for label, target in TARGETS.items():
        try:
            selected.extend(balanced_select(pools[label], target, list(policy["device_locations"])))
        except ValueError as error:
            raise ValueError(f"Insufficient independent {label} candidates") from error
    for index, row in enumerate(selected, start=1):
        row["scenario_id"] = f"v1_scn_{index:04d}"
        row["semantic_group_id"] = f"v1_sg_{index:04d}"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(selected)
    counts = Counter(row["validity_target"] for row in selected)
    manifest = {
        "status": "candidate_pending_human_review",
        "scenario_count": len(selected), "semantic_group_count": len({r["semantic_group_id"] for r in selected}),
        "category_counts": dict(counts), "target_counts": TARGETS,
        "simulator_policy": str(POLICY),
        "simulator_policy_sha256": hashlib.sha256(POLICY.read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "activation_prohibited_until_review": True,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return selected, manifest


if __name__ == "__main__":
    rows, manifest = build()
    print(f"Built {len(rows)} proposed semantic groups; status={manifest['status']}")
