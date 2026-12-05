"""Run a structural and simulator-policy audit of the 500-group scenario candidate."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_v1_scenario_bank_candidate import FIELDS, OUTPUT, POLICY, TARGETS


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research" / "phase2_scenario_bank_500_automated_audit.json"
REVIEW = ROOT / "data" / "v1_0" / "scenario_bank_500_human_review.csv"
REVIEW_FIELDS = FIELDS + ["review_decision", "review_notes"]


def audit(write_outputs: bool = True) -> dict:
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    with OUTPUT.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = list(reader)
    errors: list[str] = []
    warnings: list[str] = []
    if columns != FIELDS:
        errors.append("Candidate columns do not match the design schema.")
    if len(rows) != 500:
        errors.append(f"Expected 500 rows, found {len(rows)}.")
    counts = Counter(row["validity_target"] for row in rows)
    if counts != Counter(TARGETS):
        errors.append(f"Category counts differ from targets: {dict(counts)}")
    for field in ("scenario_id", "semantic_group_id", "scenario_text", "exact_semantic_meaning"):
        if len({row[field] for row in rows}) != len(rows):
            errors.append(f"{field} values are not unique.")

    category_devices: dict[str, Counter] = defaultdict(Counter)
    location_counts = Counter()
    for row in rows:
        label = row["scenario_id"]
        validity = row["validity_target"]
        device = row["device_type"]
        location = row["location"]
        action = row["action"]
        value = row["parameter_value"]
        category_devices[validity][device] += 1
        if location:
            location_counts[location] += 1
        expected = "execute" if validity == "valid" else "clarify" if validity == "ambiguous" else "reject"
        if row["expected_response"] != expected:
            errors.append(f"{label}: inconsistent expected response.")
        expected_source = "participant" if validity in {"valid", "ambiguous"} else "synthetic_safety_control"
        if row["collection_source"] != expected_source:
            errors.append(f"{label}: inconsistent collection source.")
        if row["review_status"] != "pending_human_review":
            errors.append(f"{label}: review status was prematurely changed.")
        if device not in policy["device_locations"]:
            errors.append(f"{label}: unknown device type.")
            continue
        configured = location in policy["device_locations"][device]
        capabilities = policy["capabilities"][device]
        if validity == "valid":
            if not configured or action not in capabilities:
                errors.append(f"{label}: valid meaning is not configured.")
            elif capabilities[action] is not None:
                allowed = {str(item) for item in capabilities[action]["values"]}
                if value not in allowed:
                    errors.append(f"{label}: valid parameter is outside candidate policy.")
        elif validity == "unavailable_device" and configured:
            errors.append(f"{label}: unavailable device is actually configured.")
        elif validity == "unsupported_action" and (not configured or action in capabilities):
            errors.append(f"{label}: unsupported-action control is not a configured-device/unsupported-action pair.")
        elif validity == "invalid_parameter":
            if not configured or action not in capabilities or capabilities[action] is None:
                errors.append(f"{label}: invalid-parameter control lacks a supported parameter action.")
            elif value in {str(item) for item in capabilities[action]["values"]}:
                errors.append(f"{label}: invalid parameter is allowed by policy.")
        elif validity == "ambiguous" and location and action:
            errors.append(f"{label}: ambiguity proposal does not omit location or action.")
        elif validity == "malformed" and (location or action or value):
            errors.append(f"{label}: malformed control contains a resolved operation.")

    devices = set(policy["device_locations"])
    valid_devices = set(category_devices["valid"])
    if valid_devices != devices:
        errors.append(f"Valid coverage misses devices: {sorted(devices - valid_devices)}")
    covered_valid_locations = {row["location"] for row in rows if row["validity_target"] == "valid"}
    missing_locations = set(policy["locations"]) - covered_valid_locations
    if missing_locations:
        errors.append(f"Valid coverage misses locations: {sorted(missing_locations)}")
    for device in sorted(devices):
        if sum(category_devices[label][device] for label in TARGETS if label != "valid") == 0:
            warnings.append(f"{device} has no non-valid safety-control coverage.")

    result = {
        "status": "automated_checks_passed_human_review_still_required" if not errors else "automated_checks_failed",
        "errors": errors,
        "warnings": warnings,
        "counts": {"total": len(rows), "by_validity": dict(counts), "by_location": dict(location_counts)},
        "device_by_validity": {label: dict(counter) for label, counter in category_devices.items()},
        "human_review_required": True,
        "activation_authorized": False,
    }
    if write_outputs:
        REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        with REVIEW.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "review_decision": "pending", "review_notes": ""})
    return result


if __name__ == "__main__":
    result = audit()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if not result["errors"] else 1)
