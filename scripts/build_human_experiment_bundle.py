"""Build a portable bundle for the frozen human scenario-validity experiment."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = [
    "requirements-external-validation.txt",
    "scripts/run_human_scenario_validity_evaluation.py",
    "scripts/candidate_v2_parameter_extractor.py",
    "scripts/frozen_sklearn_numpy_runtime.py",
    "scripts/verify_numpy_frozen_runtime.py",
    "scripts/analyze_human_scenario_validity_errors.py",
    "config/human_external_validation_v1_1.json",
    "config/grounded_char_svm_policy_v2_candidate.json",
    "config/virtual_home_v1_0_candidate.json",
    "results/human_collection_final_2026_12_02/human_commands_deidentified.csv",
    "results/human_collection_final_2026_12_02/human_collection_quality_report.json",
    "results/human_external_validation/annotation_packages_v1/manifest.json",
    "results/human_external_validation/numpy_runtime_equivalence.json",
    "results/human_external_validation/preliminary_scenario_validity_v1/summary.json",
    "results/human_external_validation/preliminary_scenario_validity_v1/replay.csv",
    "results/human_external_validation/preliminary_scenario_validity_v1/manifest.json",
    "results/human_external_validation/preliminary_scenario_validity_v1/error_analysis.json",
    "results/human_external_validation/preliminary_scenario_validity_v1/error_analysis.md",
    "results/phase2/v1_2_full_training_char_svm_policy/manifest.json",
    "results/phase2/v1_2_full_training_char_svm_policy/device_type.joblib",
    "results/phase2/v1_2_full_training_char_svm_policy/location.joblib",
    "results/phase2/v1_2_full_training_char_svm_policy/action.joblib",
    "results/phase2/v1_2_full_training_char_svm_policy/validity.joblib",
    "results/phase2/validation_robustness_v1_grounded_char_svm/device_type.joblib",
    "results/phase2/validation_robustness_v1_grounded_char_svm/location.joblib",
    "results/phase2/validation_robustness_v1_grounded_char_svm/action.joblib",
    "results/phase2/validation_robustness_v1_grounded_char_svm/validity.joblib",
]
OUTPUT_ROOT = ROOT / "outputs" / "human_external_validation_bundle_v2"
ZIP_PATH = ROOT / "outputs" / "Human_External_Validation_Experiment_v2.zip"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    missing = [relative for relative in SOURCE_FILES if not (ROOT / relative).is_file()]
    if missing:
        raise SystemExit(f"Missing bundle inputs: {missing}")
    if OUTPUT_ROOT.exists():
        raise SystemExit(f"Output already exists; overwrite refused: {OUTPUT_ROOT}")
    for relative in SOURCE_FILES:
        destination = OUTPUT_ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    readme = """# Human external-validation experiment bundle

This bundle contains the frozen Candidate V2 and full-diversity character-SVM artifacts,
the de-identified 995-command collection, and the preliminary scenario-validity runner.

Use a clean Python 3.12 environment on a machine that permits signed scientific Python binaries:

```powershell
python -m venv .venv
.venv\\Scripts\\python -m pip install -r requirements-external-validation.txt
.venv\\Scripts\\python scripts\\run_human_scenario_validity_evaluation.py results\\human_collection_final_2026_12_02\\human_commands_deidentified.csv --output-dir results\\human_external_validation\\preliminary_scenario_validity_v1
```

Do not edit model artifacts, policy, input commands, scenario mapping, or metrics before
execution. S10 is excluded from the preliminary endpoint. These are scenario-derived
validity results, not final adjudicated full-operation results.
"""
    (OUTPUT_ROOT / "README.md").write_text(readme, encoding="utf-8")
    files = [path for path in OUTPUT_ROOT.rglob("*") if path.is_file()]
    manifest = {
        "bundle_id": "human-external-validation-experiment-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": {
            path.relative_to(OUTPUT_ROOT).as_posix(): {
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
            for path in sorted(files)
        },
        "model_training_in_bundle": False,
        "expected_retained_commands": 995,
        "execution_status": "preliminary_scenario_validity_completed_with_verified_numpy_runtime",
    }
    manifest_path = OUTPUT_ROOT / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(OUTPUT_ROOT.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(OUTPUT_ROOT).as_posix())
    result = {
        "zip": str(ZIP_PATH),
        "bytes": ZIP_PATH.stat().st_size,
        "sha256": digest(ZIP_PATH),
        "files": len(manifest["files"]) + 1,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
