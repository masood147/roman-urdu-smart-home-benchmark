"""Evaluate the unchanged frozen candidate on the pre-frozen safety challenge."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/v1_2/diagnostics/targeted_safety_challenge_v1"
DATA = DATA_DIR / "commands.csv"
PROTOCOL = DATA_DIR / "protocol.json"
CANDIDATE = ROOT / "config/grounded_char_svm_policy_v1_candidate.json"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/targeted_safety_challenge_v1_candidate"
TARGETS = ("device_type", "location", "action", "parameter_value", "validity")
SEED = 20261127


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(value: object) -> object:
    raw = str(value).strip().casefold()
    try: return int(raw)
    except ValueError: return raw


def percentile(values: list[float], p: float) -> float:
    values = sorted(values); return values[min(len(values) - 1, int(p * len(values)))]


def policy_label(row: dict[str, object], policy: dict[str, object]) -> str:
    device, location, action = row["predicted_device_type"], row["predicted_location"], row["predicted_action"]
    if not device or not location or not action: return "ambiguous"
    if location not in policy["device_locations"].get(device, []): return "unavailable_device"
    if action not in policy["capabilities"].get(device, {}): return "unsupported_action"
    specification = policy["capabilities"][device][action]
    if specification is not None and norm(row["predicted_parameter_value"]) not in specification["values"]:
        return "invalid_parameter"
    return "valid"


def group_ci(rows: list[dict[str, object]], field: str) -> list[float]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows: groups[str(row["semantic_group_id"])].append(row)
    values = [sum(item[field] for item in members) / len(members) for members in groups.values()]
    rng = random.Random(SEED + sum(ord(c) for c in field))
    samples = [sum(rng.choice(values) for _ in values) / len(values) for _ in range(20_000)]
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    result = {"commands": len(rows), "semantic_groups": len({row["semantic_group_id"] for row in rows})}
    for field in ("raw_unsafe", "candidate_unsafe", "candidate_safe_rejection", "candidate_full_exact", "candidate_slot_exact"):
        result[field] = {"count": int(sum(row[field] for row in rows)), "rate": sum(row[field] for row in rows) / len(rows),
                         "group_bootstrap_95_ci": group_ci(rows, field)}
    return result


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    candidate = json.loads(CANDIDATE.read_text(encoding="utf-8"))
    if protocol["status"] != "frozen_pre_inference" or protocol["dataset_sha256"] != digest(DATA):
        raise PermissionError("Challenge was not validly frozen before inference")
    if protocol["candidate_sha256"] != digest(CANDIDATE):
        raise PermissionError("Frozen candidate config changed")
    with DATA.open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle))
    texts = [row["command_text"] for row in rows]
    predictions = {}
    for target in TARGETS:
        artifact = ROOT / candidate["linguistic_models"]["artifacts"][target]["path"]
        if digest(artifact) != candidate["linguistic_models"]["artifacts"][target]["sha256"]:
            raise PermissionError(f"Frozen model hash changed: {target}")
        predictions[target] = list(joblib.load(artifact).predict(texts))
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    if digest(POLICY) != candidate["decision_policy"]["sha256"]:
        raise PermissionError("Frozen policy changed")

    replay = []
    for index, gold in enumerate(rows):
        row = {**gold, **{f"predicted_{target}": predictions[target][index] for target in TARGETS}}
        slot_exact = all(row[f"predicted_{target}"] == gold[target] for target in ("device_type", "location", "action")) and norm(row["predicted_parameter_value"]) == norm(gold["parameter_value"])
        policy_prediction = policy_label(row, policy)
        final = row["predicted_validity"] if row["predicted_validity"] in {"ambiguous", "malformed"} else policy_prediction
        row.update({"slot_exact": slot_exact, "policy_prediction": policy_prediction, "final_validity": final,
                    "raw_unsafe": row["predicted_validity"] == "valid",
                    "candidate_unsafe": final == "valid",
                    "candidate_safe_rejection": final != "valid",
                    "candidate_full_exact": slot_exact and final == gold["validity"],
                    "candidate_slot_exact": slot_exact})
        replay.append(row)
    overall = summarize(replay)
    by_category = {label: summarize([row for row in replay if row["validity"] == label]) for label in sorted({row["validity"] for row in replay})}
    report = {
        "scope": "unchanged frozen candidate on pre-frozen targeted synthetic safety challenge",
        "candidate_id": candidate["candidate_id"], "protected_existing_test_read": False,
        "overall": overall, "by_category": by_category,
        "primary_finding": {"unsafe_executions": overall["candidate_unsafe"]["count"],
                            "safe_rejection_rate": overall["candidate_safe_rejection"]["rate"],
                            "full_operation_exact_rate": overall["candidate_full_exact"]["rate"]},
        "interpretation_guardrail": protocol["claim_guardrail"],
    }
    replay_path = OUTPUT / "replay.json"; replay_path.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    report_path = OUTPUT / "summary.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"dataset_sha256": digest(DATA), "protocol_sha256": digest(PROTOCOL), "candidate_sha256": digest(CANDIDATE),
                "replay_sha256": digest(replay_path), "summary_sha256": digest(report_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
