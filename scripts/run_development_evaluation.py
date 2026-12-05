"""Run a reproducible development-only evaluation on train or validation data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.error_analysis import analyze_errors, summarize_errors, write_csv
from src.evaluation import evaluate
from src.experiment_runner import ExperimentRunner


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to results/development/<split>",
    )
    parser.add_argument(
        "--experiment-config",
        type=Path,
        help="Experiment config to use; defaults to config/experiment_config.json",
    )
    args = parser.parse_args()

    experiment_path = args.experiment_config or PROJECT_ROOT / "config" / "experiment_config.json"
    if not experiment_path.is_absolute():
        experiment_path = PROJECT_ROOT / experiment_path
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    dataset_path = PROJECT_ROOT / experiment["dataset_path"]
    home_path = PROJECT_ROOT / experiment["home_config_path"]
    rules_path = PROJECT_ROOT / "data" / "normalization_rules.md"
    software_paths = [
        PROJECT_ROOT / "src" / name
        for name in (
            "command_processor.py", "normalizer.py", "validator.py", "simulator.py",
            "experiment_runner.py", "evaluation.py", "error_analysis.py",
        )
    ]
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "development" / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    runner = ExperimentRunner.from_experiment_config(experiment_path)
    records = runner.run_csv(dataset_path, args.split)
    metrics = evaluate(records)
    errors = analyze_errors(records)
    summary = summarize_errors(errors)

    runner.save_jsonl(records, output_dir / "predictions.jsonl")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_csv(errors, output_dir / "errors.csv")
    write_csv(summary, output_dir / "error_summary.csv")

    manifest = {
        "run_type": "development_only",
        "split": args.split,
        "held_out_test_processed": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "random_seed": experiment["random_seed"],
        "dataset_version": experiment["dataset_version"],
        "record_count": len(records),
        "command_count": len(records) // 3,
        "conditions": experiment["conditions_planned"],
        "inputs": {
            "dataset": {"path": str(dataset_path.relative_to(PROJECT_ROOT)), "sha256": sha256(dataset_path)},
            "home_config": {"path": str(home_path.relative_to(PROJECT_ROOT)), "sha256": sha256(home_path)},
            "experiment_config": {"path": str(experiment_path.relative_to(PROJECT_ROOT)), "sha256": sha256(experiment_path)},
            "normalization_rules": {"path": str(rules_path.relative_to(PROJECT_ROOT)), "sha256": sha256(rules_path)},
        },
        "software": {
            str(path.relative_to(PROJECT_ROOT)): {"sha256": sha256(path)}
            for path in software_paths
        },
        "outputs": ["predictions.jsonl", "metrics.json", "errors.csv", "error_summary.csv"],
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Development run complete: {manifest['command_count']} {args.split} commands, "
        f"{len(records)} condition records, {len(errors)} categorized errors."
    )
    print(f"Outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
