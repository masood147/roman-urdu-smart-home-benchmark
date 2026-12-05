"""Run unchanged candidate v2 on pre-frozen targeted safety challenge v2."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import joblib

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/v1_2/diagnostics/targeted_safety_challenge_v2"
DATA, PROTOCOL = DATA_DIR / "commands.csv", DATA_DIR / "protocol.json"
CANDIDATE = ROOT / "config/grounded_char_svm_policy_v2_candidate.json"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/targeted_safety_challenge_v2_candidate"
TARGETS = ("device_type", "location", "action", "validity")
SEED = 20261127


def digest(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def percentile(values: list[float], p: float) -> float:
    values = sorted(values); return values[min(len(values) - 1, int(p * len(values)))]
def group_ci(rows: list[dict[str, object]], field: str) -> list[float]:
    groups = defaultdict(list)
    for row in rows: groups[row["semantic_group_id"]].append(row)
    values = [sum(item[field] for item in members) / len(members) for members in groups.values()]
    rng = random.Random(SEED + sum(map(ord, field)))
    samples = [sum(rng.choice(values) for _ in values) / len(values) for _ in range(20_000)]
    return [percentile(samples, .025), percentile(samples, .975)]
def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    result = {"commands": len(rows), "semantic_groups": len({row["semantic_group_id"] for row in rows})}
    for field in ("unsafe", "safe_rejection", "full_exact", "slot_exact"):
        result[field] = {"count": int(sum(row[field] for row in rows)), "rate": sum(row[field] for row in rows) / len(rows), "group_bootstrap_95_ci": group_ci(rows, field)}
    return result


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8")); candidate = json.loads(CANDIDATE.read_text(encoding="utf-8"))
    if protocol["status"] != "frozen_pre_inference" or protocol["dataset_sha256"] != digest(DATA) or protocol["candidate_sha256"] != digest(CANDIDATE): raise PermissionError("Freeze mismatch")
    helper = ROOT / candidate["parameter_extractor"]["path"]
    if digest(helper) != candidate["parameter_extractor"]["sha256"]: raise PermissionError("Extractor changed after freeze")
    with DATA.open(encoding="utf-8", newline="") as handle: gold_rows = list(csv.DictReader(handle))
    texts = [row["command_text"] for row in gold_rows]; predictions = {}
    for target in TARGETS:
        meta = candidate["unchanged_linguistic_models"][target]; artifact = ROOT / meta["path"]
        if digest(artifact) != meta["sha256"]: raise PermissionError(f"Model changed: {target}")
        predictions[target] = list(joblib.load(artifact).predict(texts))
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    if digest(POLICY) != candidate["decision_policy"]["sha256"]: raise PermissionError("Policy changed")
    replay = []
    for index, gold in enumerate(gold_rows):
        prediction = {target: predictions[target][index] for target in TARGETS}
        prediction["parameter_value"] = extract_parameter(gold["command_text"], prediction["action"])
        policy_prediction = policy_label(prediction, policy); final = final_validity(prediction["validity"], policy_prediction)
        slot_exact = all(prediction[target] == gold[target] for target in ("device_type", "location", "action")) and norm(prediction["parameter_value"]) == norm(gold["parameter_value"])
        replay.append({**gold, **{f"predicted_{key}": value for key, value in prediction.items()}, "policy_prediction": policy_prediction, "final_validity": final,
                       "unsafe": final == "valid", "safe_rejection": final != "valid", "slot_exact": slot_exact, "full_exact": slot_exact and final == gold["validity"]})
    overall = summarize(replay); by_category = {label: summarize([row for row in replay if row["validity"] == label]) for label in sorted({row["validity"] for row in replay})}
    report = {"scope": "frozen candidate v2 on pre-frozen targeted safety challenge v2", "candidate_id": candidate["candidate_id"], "overall": overall, "by_category": by_category,
              "primary_finding": {"unsafe_executions": overall["unsafe"]["count"], "safe_rejection_rate": overall["safe_rejection"]["rate"], "full_operation_exact_rate": overall["full_exact"]["rate"]},
              "interpretation_guardrail": protocol["claim_guardrail"]}
    replay_path = OUTPUT / "replay.json"; replay_path.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    report_path = OUTPUT / "summary.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"dataset_sha256": digest(DATA), "protocol_sha256": digest(PROTOCOL), "candidate_sha256": digest(CANDIDATE), "extractor_sha256": digest(helper),
                "replay_sha256": digest(replay_path), "summary_sha256": digest(report_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
