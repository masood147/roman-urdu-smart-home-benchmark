from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "reproducibility"
STAGE = OUT / "Roman_Urdu_Smart_Home_Reproducibility_Package"
ZIP = OUT / "Roman_Urdu_Smart_Home_Reproducibility_Package.zip"

FILES = [
    "requirements-lock.txt",
    "research/reproducibility_environment_and_model_configuration.md",
    "research/reference_audit_v1_0.md",
    "research/final_reviewer_risk_audit.md",
    "research/v1_2_transformer_baseline_results.md",
    "results/phase2/final_experimental_freeze_v1_2/freeze.json",
    "results/phase2/final_experimental_freeze_v1_2/audit.json",
    "results/phase2/experiment_registry_v1_2/experiment_registry.csv",
    "results/phase2/experiment_registry_v1_2/experiment_registry.json",
    "results/phase2/experiment_registry_v1_2/audit.json",
    "results/phase2/v1_2_full_training_char_svm_policy/summary.json",
    "results/phase2/v1_2_grounded_mbert_policy/summary.json",
    "results/phase2/v1_2_all_family_holdout_cv/summary.json",
    "results/phase2/v1_2_all_family_holdout_statistics/statistics.json",
    "results/phase2/v1_2_colloquial_family_holdout_cv/summary.json",
    "results/phase2/v1_2_family_holdout_error_taxonomy/error_taxonomy.json",
    "results/phase2/v1_2_full_char_svm_selective_gate/summary.json",
    "results/phase2/v1_2_location_selective_gate/summary.json",
    "results/phase2/v1_2_colloquial_augmentation_curve/summary.json",
    "results/reproducibility/canonical_reproducibility_manifest.json",
    "results/submission_readiness/submission_readiness.json",
    "results/submission_readiness/submission_readiness.md",
    "scripts/audit_submission_readiness.py",
    "scripts/build_v1_2_experiment_registry.py",
    "scripts/freeze_v1_2_experimental_program.py",
    "scripts/verify_ieee_manuscript_claims.py",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    missing = [relative for relative in FILES if not (ROOT / relative).is_file()]
    if missing:
        raise SystemExit("Missing canonical artifacts:\n" + "\n".join(missing))

    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    entries = []
    for relative in FILES:
        source = ROOT / relative
        destination = STAGE / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        entries.append({
            "path": relative.replace("\\", "/"),
            "bytes": source.stat().st_size,
            "sha256": sha256(source),
        })

    readme = """# Roman Urdu Smart-Home reproducibility package

## Scope

This package preserves the frozen experimental registry, principal result summaries,
environment record, and audit scripts supporting the IEEE Access manuscript. The
registry contains 58 experiments: 2 confirmatory, 11 frozen diagnostics, and 45
post-hoc exploratory analyses.

## Important evaluation boundary

The full dataset contains 6,000 commands arranged in 500 semantic groups. The locked
test partition contains 900 commands from 75 groups. A historical 75-command subset
of that partition was consumed by an earlier authorized evaluation. The later
post-hoc experiments did not perform new locked-test inference; the remaining 825
commands must not be used for model selection.

## Data and weights availability

Raw command text and model-weight binaries are deliberately not included in this
submission-support package. Therefore this bundle supports claim auditing and result
provenance, but it is not by itself a full independent rerun package. Any manuscript
data-availability statement must make that limitation explicit and must not claim
that the dataset is publicly released.

## Verification

From the project root, with the recorded Python environment available:

```powershell
python scripts/build_v1_2_experiment_registry.py
python scripts/freeze_v1_2_experimental_program.py
python scripts/verify_ieee_manuscript_claims.py
```

Compare rebuilt files with `MANIFEST.json`. Model training or inference is not
triggered by these audit commands.
"""
    (STAGE / "README.md").write_text(readme, encoding="utf-8")
    entries.append({
        "path": "README.md",
        "bytes": (STAGE / "README.md").stat().st_size,
        "sha256": sha256(STAGE / "README.md"),
    })

    manifest = {
        "package": "Roman Urdu Smart-Home reproducibility package",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experimental_freeze": "v1.2",
        "experiment_count": 58,
        "dataset_commands": 6000,
        "semantic_groups": 500,
        "locked_test_commands": 900,
        "locked_test_groups": 75,
        "includes_raw_dataset": False,
        "includes_model_weights": False,
        "files": sorted(entries, key=lambda item: item["path"]),
    }
    (STAGE / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(STAGE.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(STAGE.parent))

    print(json.dumps({
        "directory": str(STAGE),
        "zip": str(ZIP),
        "files": len(entries) + 1,
        "zip_sha256": sha256(ZIP),
    }, indent=2))


if __name__ == "__main__":
    main()
