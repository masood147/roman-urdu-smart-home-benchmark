"""Post-hoc paired v1-v2 comparison on the frozen challenge-v2 commands."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import joblib

from candidate_v2_parameter_extractor import final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
V2_REPLAY = ROOT / "results/phase2/targeted_safety_challenge_v2_candidate/replay.json"
V1 = ROOT / "config/grounded_char_svm_policy_v1_candidate.json"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/targeted_safety_challenge_v2_v1_v2_comparison"
SEED = 20261127


def digest(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def percentile(values: list[float], p: float) -> float:
    values = sorted(values); return values[min(len(values) - 1, int(p * len(values)))]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(V2_REPLAY.read_text(encoding="utf-8")); v1 = json.loads(V1.read_text(encoding="utf-8")); policy = json.loads(POLICY.read_text(encoding="utf-8"))
    parameter_meta = v1["linguistic_models"]["artifacts"]["parameter_value"]; parameter_path = ROOT / parameter_meta["path"]
    if digest(parameter_path) != parameter_meta["sha256"]: raise PermissionError("V1 parameter model changed")
    v1_parameters = list(joblib.load(parameter_path).predict([row["command_text"] for row in rows]))
    comparisons = []
    for row, parameter in zip(rows, v1_parameters, strict=True):
        prediction = {"device_type": row["predicted_device_type"], "location": row["predicted_location"], "action": row["predicted_action"], "parameter_value": parameter}
        v1_policy = policy_label(prediction, policy); v1_final = final_validity(row["predicted_validity"], v1_policy)
        v1_slot = all(prediction[target] == row[target] for target in ("device_type", "location", "action")) and norm(parameter) == norm(row["parameter_value"])
        comparisons.append({"challenge_id": row["challenge_id"], "semantic_group_id": row["semantic_group_id"], "validity": row["validity"],
                            "v1_parameter": parameter, "v2_parameter": row["predicted_parameter_value"],
                            "v1_unsafe": v1_final == "valid", "v2_unsafe": row["unsafe"],
                            "v1_full_exact": v1_slot and v1_final == row["validity"], "v2_full_exact": row["full_exact"]})
    groups = defaultdict(list)
    for row in comparisons: groups[row["semantic_group_id"]].append(row)
    def paired(metric: str) -> dict[str, object]:
        differences = [sum(row[f"v2_{metric}"] - row[f"v1_{metric}"] for row in members) / len(members) for members in groups.values()]
        observed = sum(differences) / len(differences); rng = random.Random(SEED + sum(map(ord, metric)))
        boot = [sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(20_000)]
        perm_rng = random.Random(SEED + 100 + sum(map(ord, metric))); exceed = 0
        for _ in range(100_000):
            statistic = abs(sum(value if perm_rng.random() < .5 else -value for value in differences) / len(differences))
            exceed += statistic >= abs(observed) - 1e-15
        return {"v2_minus_v1_rate": observed, "cluster_bootstrap_95_ci": [percentile(boot, .025), percentile(boot, .975)],
                "paired_group_sign_permutation_p": (exceed + 1) / 100_001}
    report = {
        "scope": "post-hoc controlled v1-v2 comparison on frozen challenge v2",
        "commands": len(rows), "semantic_groups": len(groups),
        "v1": {"unsafe_executions": sum(row["v1_unsafe"] for row in comparisons), "unsafe_rate": sum(row["v1_unsafe"] for row in comparisons) / len(rows),
               "full_operation_exact_rate": sum(row["v1_full_exact"] for row in comparisons) / len(rows)},
        "v2": {"unsafe_executions": sum(row["v2_unsafe"] for row in comparisons), "unsafe_rate": sum(row["v2_unsafe"] for row in comparisons) / len(rows),
               "full_operation_exact_rate": sum(row["v2_full_exact"] for row in comparisons) / len(rows)},
        "paired_effects": {"unsafe": paired("unsafe"), "full_operation_exact": paired("full_exact")},
        "interpretation": "Both systems share device, location, action, validity models and policy; only parameter extraction differs.",
        "guardrail": "Comparison was specified after viewing candidate-v2 challenge results and is exploratory.",
    }
    report_path = OUTPUT / "comparison.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"v2_replay_sha256": digest(V2_REPLAY), "v1_candidate_sha256": digest(V1), "v1_parameter_model_sha256": digest(parameter_path),
                "comparison_sha256": digest(report_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
