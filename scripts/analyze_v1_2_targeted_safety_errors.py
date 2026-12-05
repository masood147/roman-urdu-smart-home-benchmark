"""Post-hoc clustered comparison and root-cause audit for safety challenge v1."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "results/phase2/targeted_safety_challenge_v1_candidate/replay.json"
OUTPUT = ROOT / "results/phase2/targeted_safety_challenge_v1_error_analysis"
SEED = 20261127


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], p: float) -> float:
    values = sorted(values); return values[min(len(values) - 1, int(p * len(values)))]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(REPLAY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows: groups[row["semantic_group_id"]].append(row)
    differences = [sum(row["candidate_unsafe"] - row["raw_unsafe"] for row in members) / len(members) for members in groups.values()]
    observed = sum(differences) / len(differences)
    rng = random.Random(SEED)
    boot = [sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(20_000)]
    perm_rng = random.Random(SEED + 1); exceed = 0
    for _ in range(100_000):
        statistic = abs(sum(value if perm_rng.random() < .5 else -value for value in differences) / len(differences))
        exceed += statistic >= abs(observed) - 1e-15
    unsafe = [row for row in rows if row["candidate_unsafe"]]
    report = {
        "scope": "post-hoc error audit of pre-frozen targeted safety challenge",
        "commands": len(rows), "semantic_groups": len(groups),
        "paired_unsafe_rate_delta_candidate_minus_raw": observed,
        "cluster_bootstrap_95_ci": [percentile(boot, .025), percentile(boot, .975)],
        "paired_group_sign_permutation_p": (exceed + 1) / 100_001,
        "remaining_unsafe_commands": len(unsafe),
        "remaining_unsafe_semantic_groups": len({row["semantic_group_id"] for row in unsafe}),
        "unsafe_by_gold_action": dict(Counter(row["action"] for row in unsafe)),
        "unsafe_by_variation": dict(Counter(row["variation_type"] for row in unsafe)),
        "parameter_substitution_pairs": dict(Counter(f"{row['parameter_value']}->{row['predicted_parameter_value']}" for row in unsafe)),
        "root_cause": "The closed-set parameter-value classifier maps unseen invalid values to allowed training labels; the downstream allow-list then receives an apparently valid value.",
        "recommended_future_candidate_change": "Use deterministic text-level parameter extraction before allow-list validation; this would create candidate v2 and requires a separately frozen evaluation.",
        "guardrail": "This audit is post-hoc. It may motivate candidate v2 but cannot be used to reinterpret challenge v1 as successful exact grounding.",
    }
    report_path = OUTPUT / "error_analysis.json"; report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "unsafe_cases.csv"
    fields = ["challenge_id", "semantic_group_id", "variation_type", "command_text", "action", "parameter_value", "predicted_parameter_value", "predicted_validity", "policy_prediction", "final_validity"]
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows({field: row[field] for field in fields} for row in unsafe)
    manifest = {"replay_sha256": digest(REPLAY), "analysis_sha256": digest(report_path), "unsafe_cases_sha256": digest(table_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
