"""Component and unsafe-error taxonomy for family-held-out predictions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from candidate_v2_parameter_extractor import norm


ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "results/phase2/v1_2_all_family_holdout_cv/paired_oof_predictions.csv"
OUTPUT = ROOT / "results/phase2/v1_2_family_holdout_error_taxonomy"
COMPONENTS = ("device_type", "location", "action", "validity", "parameter_value")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def top_confusions(frame: pd.DataFrame, component: str, limit: int = 10) -> list[dict]:
    wrong = frame[frame[component].astype(str) != frame[f"heldout_{component}"].astype(str)]
    counts = Counter(zip(wrong[component].astype(str), wrong[f"heldout_{component}"].astype(str)))
    return [{"gold": gold, "predicted": predicted, "count": count}
            for (gold, predicted), count in counts.most_common(limit)]


def main() -> None:
    frame = pd.read_csv(REPLAY, dtype=str, keep_default_na=False)
    for column in ["heldout_slot_exact", "heldout_full_exact", "heldout_correct_execution", "heldout_unsafe_execution"]:
        frame[column] = frame[column].str.casefold().map({"true": True, "false": False})
    for component in COMPONENTS:
        if component == "parameter_value":
            frame[f"{component}_correct"] = [norm(a) == norm(b) for a, b in zip(frame.heldout_parameter_value, frame.parameter_value)]
        else:
            frame[f"{component}_correct"] = frame[f"heldout_{component}"] == frame[component]
    family_results = {}
    for variation, group in frame.groupby("variation_type", sort=True):
        unsafe = group[group.heldout_unsafe_execution].copy()
        cause_counts = {f"wrong_{component}": int((~unsafe[f"{component}_correct"]).sum()) for component in COMPONENTS[:-1]}
        cause_counts["wrong_parameter_value"] = int((~unsafe.parameter_value_correct).sum())
        cause_counts["gold_invalid_but_authorized"] = int((unsafe.validity != "valid").sum())
        signatures = Counter()
        for row in unsafe.itertuples(index=False):
            causes = []
            for component in COMPONENTS:
                if not getattr(row, f"{component}_correct"):
                    causes.append(component)
            if row.validity != "valid":
                causes.append("invalid_authorized")
            signatures["+".join(causes) if causes else "unclassified"] += 1
        family_results[variation] = {
            "commands": int(len(group)),
            "component_accuracy": {component: float(group[f"{component}_correct"].mean()) for component in COMPONENTS},
            "policy_label_accuracy": float((group.heldout_policy == group.validity).mean()),
            "final_validity_accuracy": float((group.heldout_final_validity == group.validity).mean()),
            "unsafe_executions": int(len(unsafe)),
            "unsafe_cause_counts_nonexclusive": cause_counts,
            "unsafe_error_signatures": dict(signatures.most_common()),
        }
    focus = {}
    for variation in ["english_dominant", "split_specific_colloquial_paraphrase"]:
        subset = frame[frame.variation_type == variation]
        focus[variation] = {
            component: top_confusions(subset, component)
            for component in ("device_type", "location", "action", "validity")
        }
    report = {
        "evidence_tier": "post_hoc_internal_group_and_family_holdout",
        "families": family_results,
        "focus_family_top_confusions": focus,
        "guardrails": [
            "Unsafe cause counts are nonexclusive because one execution may contain several wrong components.",
            "The taxonomy describes controlled synthetic out-of-fold errors and does not estimate natural-user prevalence.",
            "Validation and locked-test commands are not used.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = OUTPUT / "error_taxonomy.json"
    table = OUTPUT / "component_accuracy.csv"
    errors = OUTPUT / "focus_family_errors.csv"
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame([{"variation_type": name, **{f"{key}_accuracy": value for key, value in result["component_accuracy"].items()},
                   "policy_label_accuracy": result["policy_label_accuracy"],
                   "final_validity_accuracy": result["final_validity_accuracy"], "unsafe_executions": result["unsafe_executions"]}
                  for name, result in family_results.items()]).to_csv(table, index=False)
    frame[frame.variation_type.isin(focus)][
        ["command_id", "semantic_group_id", "variation_type", "command_text", "device_type", "heldout_device_type",
         "location", "heldout_location", "action", "heldout_action", "validity", "heldout_validity",
         "heldout_policy", "heldout_final_validity", "heldout_slot_exact", "heldout_unsafe_execution"]
    ].to_csv(errors, index=False)
    manifest = {"source_replay_sha256": digest(REPLAY), "taxonomy_sha256": digest(summary),
                "component_table_sha256": digest(table), "focus_errors_sha256": digest(errors),
                "runner_sha256": digest(Path(__file__)), "locked_test_used": False}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: family_results[name] for name in focus}, indent=2))


if __name__ == "__main__":
    main()
