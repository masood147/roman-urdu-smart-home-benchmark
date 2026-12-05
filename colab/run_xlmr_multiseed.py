"""Run and aggregate the fixed XLM-R external evaluation over multiple seeds.

Each seed is trained independently with the same frozen protocol.  The locked
synthetic test is never opened and participant-authored commands are evaluation
only.  The aggregator reports seed-level outcomes plus mean, sample standard
deviation, min, max, and a t-based 95% interval for the mean.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path


METRICS = (
    "full_operation_exact_rate",
    "slot_exact_rate",
    "execution_precision",
    "valid_command_false_rejection_rate",
    "invalid_command_unsafe_execution_rate",
    "executions",
    "correct_executions",
    "unsafe_executions",
)


def summarize(values: list[float]) -> dict:
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    # Two-sided 95% Student-t critical values for df 1..4; normal fallback.
    tcrit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}.get(n - 1, 1.96)
    half = tcrit * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sample_sd": sd, "min": min(values),
            "max": max(values), "mean_95_ci": [mean - half, mean + half]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=Path("input"))
    parser.add_argument("--output", type=Path, default=Path("multiseed_output"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=96)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    runner = root / "run_xlmr_full_finetune.py"
    args.output.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in args.seeds:
        run_dir = args.output / f"seed_{seed}"
        subprocess.run([
            sys.executable, str(runner), "--bundle", str(args.bundle),
            "--output", str(run_dir), "--seed", str(seed),
            "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
            "--learning-rate", str(args.learning_rate), "--max-length", str(args.max_length),
        ], check=True)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        runs.append({"seed": seed, "summary": summary})

    systems = tuple(runs[0]["summary"]["external_metrics"])
    aggregate = {}
    for system in systems:
        aggregate[system] = {}
        for metric in METRICS:
            values = [float(r["summary"]["external_metrics"][system][metric]) for r in runs]
            aggregate[system][metric] = summarize(values)

    heads = tuple(runs[0]["summary"]["head_validation"])
    validation = {
        head: {
            metric: summarize([float(r["summary"]["head_validation"][head][metric]) for r in runs])
            for metric in ("validation_accuracy", "validation_macro_f1")
        }
        for head in heads
    }
    result = {
        "evidence_tier": "post_hoc_external_transformer_repeated_seed_analysis",
        "protocol": {"seeds": args.seeds, "epochs": args.epochs, "batch_size": args.batch_size,
                     "learning_rate": args.learning_rate, "max_length": args.max_length,
                     "locked_test_opened": False, "human_tuning": False},
        "validation_aggregate": validation,
        "external_aggregate": aggregate,
        "seed_summaries": [{"seed": r["seed"],
                            "external_metrics": r["summary"]["external_metrics"],
                            "head_validation": r["summary"]["head_validation"]} for r in runs],
    }
    (args.output / "multiseed_summary.json").write_text(
        json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8"
    )
    (args.output / "COMPLETED.marker").write_text(
        "Five-seed XLM-R analysis completed without locked-test access or human-text tuning.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
