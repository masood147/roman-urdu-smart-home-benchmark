"""Wilson bounds for zero-event safety results at command and group level."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "results/phase2/targeted_safety_challenge_v2_candidate/replay.json"
OUTPUT = ROOT / "results/phase2/targeted_safety_challenge_v2_zero_event_uncertainty"


def digest(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def wilson(successes: int, trials: int, z: float = 1.959963984540054) -> list[float]:
    proportion = successes / trials; denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials)) / denominator
    lower = max(0.0, center - half)
    return [0.0 if lower < 1e-15 else lower, min(1.0, center + half)]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(REPLAY.read_text(encoding="utf-8"))
    groups = sorted({row["semantic_group_id"] for row in rows})
    unsafe_commands = sum(row["unsafe"] for row in rows)
    unsafe_groups = sum(any(row["unsafe"] for row in rows if row["semantic_group_id"] == group) for group in groups)
    report = {
        "scope": "zero-event uncertainty for candidate-v2 targeted challenge",
        "unsafe_commands": unsafe_commands, "commands": len(rows),
        "command_level_unsafe_rate_wilson_95_ci": wilson(unsafe_commands, len(rows)),
        "unsafe_semantic_groups": unsafe_groups, "semantic_groups": len(groups),
        "group_level_any_unsafe_rate_wilson_95_ci": wilson(unsafe_groups, len(groups)),
        "primary_interpretation": "Zero observed unsafe executions does not establish zero population risk; the group-level 95% upper bound is the conservative targeted-challenge uncertainty statement.",
        "guardrail": "Wilson bounds are descriptive for this researcher-authored synthetic challenge and do not establish deployment safety.",
    }
    path = OUTPUT / "uncertainty.json"; path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {"replay_sha256": digest(REPLAY), "uncertainty_sha256": digest(path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
