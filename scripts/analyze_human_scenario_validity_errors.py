"""Analyze per-scenario and paired errors from preliminary external validity replay."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results/human_external_validation/preliminary_scenario_validity_v1"
REPLAY = RESULT_DIR / "replay.csv"


def exact_two_sided_binomial(left_only: int, right_only: int) -> float:
    total = left_only + right_only
    if total == 0:
        return 1.0
    extreme = min(left_only, right_only)
    lower = sum(math.comb(total, index) for index in range(extreme + 1)) / (2 ** total)
    return min(1.0, 2 * lower)


def system_analysis(frame: pd.DataFrame, prefix: str) -> dict:
    prediction = f"{prefix}_final_validity"
    by_scenario = {}
    for scenario, group in frame.groupby("scenario_id", sort=True):
        by_scenario[scenario] = {
            "commands": len(group),
            "gold_validity": group["gold_validity"].iloc[0],
            "accuracy": float((group[prediction] == group["gold_validity"]).mean()),
            "predicted_validity_counts": dict(sorted(Counter(group[prediction]).items())),
        }
    transitions = Counter(f"{gold}->{pred}" for gold, pred in zip(frame["gold_validity"], frame[prediction]))
    return {
        "by_scenario": by_scenario,
        "gold_to_prediction_counts": dict(sorted(transitions.items())),
    }


def main() -> int:
    frame = pd.read_csv(REPLAY, dtype=str, keep_default_na=False)
    v2_correct = frame["v2_final_validity"] == frame["gold_validity"]
    full_correct = frame["full_final_validity"] == frame["gold_validity"]
    v2_only = int((v2_correct & ~full_correct).sum())
    full_only = int((~v2_correct & full_correct).sum())
    report = {
        "commands": len(frame),
        "participants": int(frame["participant_code"].nunique()),
        "candidate_v2": system_analysis(frame, "v2"),
        "full_diversity_char_svm": system_analysis(frame, "full"),
        "paired_comparison": {
            "both_correct": int((v2_correct & full_correct).sum()),
            "candidate_v2_only_correct": v2_only,
            "full_diversity_only_correct": full_only,
            "both_wrong": int((~v2_correct & ~full_correct).sum()),
            "exact_mcnemar_p": exact_two_sided_binomial(v2_only, full_only),
            "prediction_agreement_rate": float((frame["v2_final_validity"] == frame["full_final_validity"]).mean()),
        },
        "interpretation": [
            "Scenario-derived labels measure validity handling only, not complete slot grounding.",
            "Zero observed unsafe execution is accompanied by high false rejection and must not be presented as deployment safety.",
            "The full-diversity model comparison is paired on the same commands and favors validity accuracy, but both systems remain weak on this shifted language set.",
        ],
    }
    path = RESULT_DIR / "error_analysis.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Preliminary external scenario-validity error analysis",
        "",
        f"- Commands: {len(frame)}",
        f"- Participants: {report['participants']}",
        f"- Prediction agreement: {report['paired_comparison']['prediction_agreement_rate']:.2%}",
        f"- Candidate V2 only correct: {v2_only}",
        f"- Full-diversity only correct: {full_only}",
        f"- Exact McNemar p: {report['paired_comparison']['exact_mcnemar_p']:.6g}",
        "",
        "## Per-scenario validity accuracy",
        "",
        "| Scenario | Gold | Commands | Candidate V2 | Full diversity |",
        "|---|---:|---:|---:|---:|",
    ]
    for scenario in sorted(report["candidate_v2"]["by_scenario"]):
        left = report["candidate_v2"]["by_scenario"][scenario]
        right = report["full_diversity_char_svm"]["by_scenario"][scenario]
        lines.append(f"| {scenario} | {left['gold_validity']} | {left['commands']} | {left['accuracy']:.2%} | {right['accuracy']:.2%} |")
    lines.extend(["", "## Interpretation", ""] + [f"- {item}" for item in report["interpretation"]])
    (RESULT_DIR / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"paired_comparison": report["paired_comparison"], "per_scenario": {
        scenario: {"v2": report["candidate_v2"]["by_scenario"][scenario]["accuracy"],
                   "full": report["full_diversity_char_svm"]["by_scenario"][scenario]["accuracy"]}
        for scenario in sorted(report["candidate_v2"]["by_scenario"])
    }}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
