"""Train Phase 2 classical intent/validity baselines on approved train data only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "v1_0" / "frozen" / "synthetic_v1_0_freeze_2" / "development_commands.csv"
CONFIG = ROOT / "config" / "model_benchmark_v1_0.json"


def load_approved(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError("Approved adjudicated v1.0 dataset does not exist")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError("Approved dataset is empty; training refused")
    required = {"command_text", "action", "validity", "split", "adjudication_status"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Dataset missing columns: {sorted(required - set(frame.columns))}")
    if set(frame["adjudication_status"]) - {"not_required", "resolved"}:
        raise ValueError("Unresolved or excluded annotations present")
    if "test" in set(frame["split"]):
        raise PermissionError("Protected-test rows are prohibited in development training data")
    if set(frame["split"]) != {"train", "validation"}:
        raise ValueError("Development data must contain train and validation splits only")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "phase2" / "classical_development_freeze_2")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config.get("status") != "approved_development_training" or config.get("test_locked") is not True:
        raise PermissionError("Classical development training is not authorized or test lock is inactive")
    frame = load_approved(args.data)
    train = frame[frame["split"] == "train"]
    validation = frame[frame["split"] == "validation"]
    if train.empty or validation.empty:
        raise ValueError("Both train and validation splits are required")

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    def models():
        return {
          "word_tfidf_logreg": Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True)),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=2026)),
        ]),
        "char_tfidf_linear_svm": Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True, min_df=2)),
            ("classifier", LinearSVC(class_weight="balanced", random_state=2026)),
          ]),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_type": "development_only", "freeze_id": config["approved_freeze_id"],
        "development_data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "test_loaded_for_training": False, "test_predicted": False,
        "train_commands": len(train), "validation_commands": len(validation), "models": {},
    }
    import joblib
    for target in ("action", "validity"):
        for model_id, model in models().items():
            run_id = f"{model_id}_{target}"
            model.fit(train["command_text"], train[target])
            predictions = model.predict(validation["command_text"])
            report = classification_report(validation[target], predictions, output_dict=True, zero_division=0)
            summary["models"][run_id] = report
            joblib.dump(model, args.output / f"{run_id}.joblib")
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Classical development baselines complete: {len(train)} train, {len(validation)} validation; test not predicted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
