"""Run the single frozen v0.4 held-out experiment only after explicit authorization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.error_analysis import analyze_errors, summarize_errors, write_csv
from src.evaluation import evaluate
from src.experiment_runner import ExperimentRunner


FREEZE = ROOT / "data" / "versions" / "freeze_manifest_v0_4_candidate.json"
ACTIVATION = ROOT / "data" / "versions" / "activation_record_v0_4.json"
AUTHORIZATION = ROOT / "data" / "versions" / "final_test_authorization_v0_4.json"
CONFIG = ROOT / "config" / "experiment_config_v0_4_active_locked.json"
OUTPUT = ROOT / "results" / "final" / "pilot_v0_4_freeze_1"
REQUIRED_TEXT = (
    "I authorize one final held-out test run for freeze `pilot-v0.4.0-candidate-freeze-1`. "
    "After the run, no system or dataset tuning may use held-out outcomes."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_gate() -> tuple[dict, dict, dict]:
    if not AUTHORIZATION.is_file():
        raise PermissionError("Final held-out authorization record is absent")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    activation = json.loads(ACTIVATION.read_text(encoding="utf-8"))
    authorization = json.loads(AUTHORIZATION.read_text(encoding="utf-8"))
    if activation.get("freeze_id") != freeze.get("freeze_id"):
        raise PermissionError("Activation does not reference the current freeze")
    if not activation.get("candidate_activation_authorized"):
        raise PermissionError("Candidate activation is not authorized")
    if authorization.get("authorization_text") != REQUIRED_TEXT:
        raise PermissionError("Final authorization text does not match the required declaration")
    if authorization.get("freeze_id") != freeze.get("freeze_id"):
        raise PermissionError("Final authorization references a different freeze")
    if authorization.get("activation_id") != activation.get("activation_id"):
        raise PermissionError("Final authorization references a different activation")
    if authorization.get("final_experiment_authorized") is not True:
        raise PermissionError("Final experiment authorization flag is false")
    if authorization.get("consumed") is True:
        raise PermissionError("Final authorization has already been consumed")
    if OUTPUT.exists():
        raise PermissionError("Final output directory already exists; refusing a repeated run")
    for relative, metadata in freeze["files"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != metadata["sha256"]:
            raise PermissionError(f"Frozen artifact mismatch: {relative}")
    return freeze, activation, authorization


def main() -> int:
    freeze, activation, authorization = verify_gate()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config.get("test_locked") is not True:
        raise PermissionError("Expected a locked active config before controlled unsealing")
    dataset = ROOT / config["dataset_path"]
    OUTPUT.mkdir(parents=True, exist_ok=False)

    runner = ExperimentRunner.from_experiment_config(CONFIG)
    records = runner.run_csv(dataset, "test", allow_test=True)
    metrics = evaluate(records)
    errors = analyze_errors(records)
    runner.save_jsonl(records, OUTPUT / "predictions.jsonl")
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(errors, OUTPUT / "errors.csv")
    write_csv(summarize_errors(errors), OUTPUT / "error_summary.csv")
    run_manifest = {
        "run_type": "single_final_held_out",
        "freeze_id": freeze["freeze_id"],
        "activation_id": activation["activation_id"],
        "authorization_id": authorization["authorization_id"],
        "dataset_sha256": freeze["files"][config["dataset_path"]]["sha256"],
        "test_command_count": freeze["test_row_count"],
        "condition_record_count": len(records),
        "held_out_test_processed": True,
        "post_test_tuning_prohibited": True,
        "outputs": ["predictions.jsonl", "metrics.json", "errors.csv", "error_summary.csv"],
    }
    (OUTPUT / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    authorization["consumed"] = True
    authorization["result_manifest"] = str((OUTPUT / "run_manifest.json").relative_to(ROOT))
    AUTHORIZATION.write_text(json.dumps(authorization, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Final held-out run complete: {freeze['test_row_count']} commands, {len(records)} condition records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
