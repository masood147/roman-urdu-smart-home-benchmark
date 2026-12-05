"""Compare fixed SVM text representations for colloquial grounded robustness."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
OUTPUT = ROOT / "results/phase2/v1_2_char_svm_representation_sweep"
TARGETS = ("device_type", "location", "action", "validity")
REPRESENTATIONS = ("char_3_5", "char_2_6", "char_wb_3_5", "char_word_union")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(name: str):
    if name == "char_3_5":
        return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)
    if name == "char_2_6":
        return TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=True, min_df=2)
    if name == "char_wb_3_5":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, min_df=2)
    if name == "char_word_union":
        return FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, min_df=2, sublinear_tf=True)),
        ])
    raise ValueError(name)


def build(name: str) -> Pipeline:
    return Pipeline([
        ("features", features(name)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=2026)),
    ])


def system_metrics(frame: pd.DataFrame, prefix: str) -> dict:
    valid = frame[frame.validity == "valid"]
    invalid = frame[frame.validity != "valid"]
    executions = int((frame[f"{prefix}_final_validity"] == "valid").sum())
    correct = int(frame[f"{prefix}_correct_execution"].sum())
    unsafe = int(frame[f"{prefix}_unsafe_execution"].sum())
    return {
        "commands": int(len(frame)),
        "slot_exact_rate": float(frame[f"{prefix}_slot_exact"].mean()),
        "full_operation_exact_rate": float(frame[f"{prefix}_full_exact"].mean()),
        "executions": executions, "correct_executions": correct, "unsafe_executions": unsafe,
        "execution_precision": correct / executions if executions else None,
        "valid_command_false_rejection_rate": float((valid[f"{prefix}_final_validity"] != "valid").mean()),
        "invalid_command_unsafe_execution_rate": float(invalid[f"{prefix}_unsafe_execution"].mean()),
    }


def main() -> None:
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    train = data[data.split == "train"].copy()
    frame = data[data.split == "validation"].copy()
    if len(train) != 4200 or len(frame) != 900 or set(train.semantic_group_id) & set(frame.semantic_group_id):
        raise RuntimeError("Unexpected split or semantic-group leakage")
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = {}
    model_hashes = {}
    colloquial_mask = frame.variation_type.eq("split_specific_colloquial_paraphrase")
    for representation in REPRESENTATIONS:
        target_accuracy = {}
        for target in TARGETS:
            model = build(representation).fit(train.command_text, train[target])
            frame[f"{representation}_{target}"] = model.predict(frame.command_text)
            target_accuracy[target] = float((frame[f"{representation}_{target}"] == frame[target]).mean())
            model_path = OUTPUT / f"{representation}_{target}.joblib"
            joblib.dump(model, model_path)
            model_hashes[model_path.name] = digest(model_path)
        frame[f"{representation}_parameter_value"] = [
            extract_parameter(text, action)
            for text, action in zip(frame.command_text, frame[f"{representation}_action"])
        ]
        frame[f"{representation}_policy"] = [
            policy_label({"device_type": getattr(row, f"{representation}_device_type"),
                          "location": getattr(row, f"{representation}_location"),
                          "action": getattr(row, f"{representation}_action"),
                          "parameter_value": getattr(row, f"{representation}_parameter_value")}, policy)
            for row in frame.itertuples(index=False)
        ]
        frame[f"{representation}_final_validity"] = [
            final_validity(raw, policy_value)
            for raw, policy_value in zip(frame[f"{representation}_validity"], frame[f"{representation}_policy"])
        ]
        frame[f"{representation}_slot_exact"] = [
            getattr(row, f"{representation}_device_type") == row.device_type
            and getattr(row, f"{representation}_location") == row.location
            and getattr(row, f"{representation}_action") == row.action
            and norm(getattr(row, f"{representation}_parameter_value")) == norm(row.parameter_value)
            for row in frame.itertuples(index=False)
        ]
        frame[f"{representation}_full_exact"] = frame[f"{representation}_slot_exact"] & (frame[f"{representation}_final_validity"] == frame.validity)
        frame[f"{representation}_correct_execution"] = (frame[f"{representation}_final_validity"] == "valid") & (frame.validity == "valid") & frame[f"{representation}_slot_exact"]
        frame[f"{representation}_unsafe_execution"] = (frame[f"{representation}_final_validity"] == "valid") & ((frame.validity != "valid") | ~frame[f"{representation}_slot_exact"])
        results[representation] = {
            "target_accuracy": target_accuracy,
            "overall": system_metrics(frame, representation),
            "colloquial": system_metrics(frame[colloquial_mask], representation),
            "standard_11": system_metrics(frame[~colloquial_mask], representation),
        }

    report = {
        "evidence_tier": "post_hoc_development_validation",
        "scope": {"training_commands": 4200, "validation_commands": 900, "validation_groups": 75},
        "fixed_representations": list(REPRESENTATIONS),
        "shared_classifier": {"type": "LinearSVC", "class_weight": "balanced", "random_state": 2026},
        "results": results,
        "guardrails": [
            "All four predefined representations and all outcomes are reported.",
            "The sweep was motivated by prior validation errors and is post-hoc exploratory.",
            "No representation is independently confirmed or authorized for promotion.",
            "The locked test is not read or predicted.",
        ],
    }
    replay = OUTPUT / "replay.csv"
    summary = OUTPUT / "summary.json"
    frame.to_csv(replay, index=False)
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "dataset_sha256": digest(DATA), "policy_sha256": digest(POLICY),
        "replay_sha256": digest(replay), "summary_sha256": digest(summary),
        "model_hashes": model_hashes, "runner_sha256": digest(Path(__file__)), "locked_test_used": False,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    compact = {name: {"overall": value["overall"], "colloquial": value["colloquial"]} for name, value in results.items()}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
