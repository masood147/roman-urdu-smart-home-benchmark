"""Run reproducibility checks and report evidence-readiness without unsealing tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> bool:
    result = subprocess.run(command, cwd=ROOT, check=False)
    return result.returncode == 0


def main() -> int:
    checks = {
        "active_dataset_validation": run([sys.executable, "-m", "src.dataset_validation"]),
        "candidate_dataset_validation": run([sys.executable, "-m", "src.candidate_dataset_validation"]),
        "automated_tests": run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]),
    }
    experiment = json.loads((ROOT / "config" / "experiment_config.json").read_text(encoding="utf-8"))
    checks["active_config_still_v02"] = (
        experiment["dataset_version"] == "pilot-0.2.0"
        and experiment["home_config_path"] == "config/virtual_home.json"
        and experiment["test_locked"] is True
    )
    with (ROOT / "data" / "versions" / "annotation_review_v0_3_blind.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        review = list(csv.DictReader(handle))
    pending = sum(row["reviewer_decision"] == "pending" for row in review)
    checks["blind_review_package_complete"] = len(review) == 219

    report = {
        "checks": checks,
        "all_internal_checks_pass": all(checks.values()),
        "candidate_review_pending_rows": pending,
        "candidate_activation_ready": pending == 0 and all(checks.values()),
        "final_experiment_authorized": False,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["all_internal_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

