from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "reproducibility"
STAGE = OUT / "Roman_Urdu_Smart_Home_Submission_Review_Artifact"
ZIP = OUT / "Roman_Urdu_Smart_Home_Submission_Review_Artifact.zip"

INCLUDE = [
    "requirements-lock.txt",
    "CITATION.cff",
    "config",
    "data/dataset_card.md",
    "data/dataset_schema.md",
    "data/annotation_guidelines.md",
    "data/normalization_rules.md",
    "data/external_validation_collection_template.csv",
    "data/v1_2",
    "research/evaluation_metrics.md",
    "research/experiment_configuration_matrix.md",
    "research/reproducibility_environment_and_model_configuration.md",
    "research/final_reviewer_risk_audit.md",
    "research/external_validation_protocol_v1_0.md",
    "research/controlled_access_data_protocol.md",
    "research/final_submission_reviewer_audit_2026_12_02.md",
    "research/twelve_weakness_remediation_matrix.md",
    "results/phase2/experiment_registry_v1_2",
    "results/phase2/final_experimental_freeze_v1_2",
    "results/phase2/v1_2_full_training_char_svm_policy",
    "results/phase2/v1_2_grounded_mbert_policy",
    "results/phase2/v1_2_all_family_holdout_cv",
    "results/phase2/v1_2_all_family_holdout_statistics",
    "results/phase2/v1_2_colloquial_family_holdout_cv",
    "results/phase2/v1_2_family_holdout_error_taxonomy",
    "results/phase2/v1_2_colloquial_augmentation_curve",
    "results/phase2/v1_2_full_char_svm_selective_gate",
    "results/phase2/v1_2_location_selective_gate",
    "results/human_external_validation/annotation_agreement_300_v1/annotation_agreement.json",
    "results/human_external_validation/annotation_agreement_300_v1/manifest.json",
    "results/human_external_validation/full_operation_300_v1/summary.json",
    "results/human_external_validation/full_operation_300_v1/statistics/statistical_analysis.json",
    "results/human_external_validation/full_operation_300_v1/statistics/per_validity.csv",
    "results/human_external_validation/full_operation_300_all_sensitivity_v1/summary.json",
    "results/human_external_validation/full_operation_300_all_sensitivity_v1/statistics/statistical_analysis.json",
    "results/human_external_validation/full_operation_300_all_sensitivity_v1/statistics/per_validity.csv",
    "results/human_external_validation/xlmr_full_finetune_external_v1",
    "results/xlmr_multiseed_external_2026_12_03",
    "colab/run_xlmr_full_finetune.py",
    "colab/run_xlmr_multiseed.py",
    "colab/XLMR_Multiseed_External_Evaluation.ipynb",
    "scripts",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_entry(relative: str) -> None:
    source = ROOT / relative
    destination = STAGE / relative
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def main() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    for relative in INCLUDE:
        copy_entry(relative)

    readme = """# Roman Urdu Smart Home Submission Review Artifact

This confidential-review artifact supports claim auditing and reproducibility for the
experimental-freeze manuscript. It includes the 6,000-command controlled synthetic
dataset, frozen split and diagnostic files, documentation, configurations, executable
scripts, the 58-entry experiment registry, principal saved outputs, and environment
metadata.

The public benchmark command text is author-developed synthetic material with
limited AI drafting assistance. It is not genuine-user language. The bundle also
contains aggregate statistics and manifests from the participant-authored external
evaluation, but it excludes participant-authored row-level text and the restricted
identity mapping. The locked synthetic partition contains 900 commands in 75
semantic groups. Only a historical 75-command subset was consumed; the remaining
825 commands must not be used for candidate selection or additional post-hoc inference.

Trained model binaries and third-party base-model checkpoints are not included.
Classical models can be regenerated from the included data and scripts. Transformer
and compact-language-model reconstruction requires the recorded upstream checkpoints
and compliance with their original licenses. This bundle is not a public archive and
does not supply a DOI; repository, license, and persistent identifier remain author
submission decisions.
"""
    (STAGE / "README.md").write_text(readme, encoding="utf-8")

    files = []
    for path in sorted(STAGE.rglob("*")):
        if path.is_file():
            files.append({
                "path": path.relative_to(STAGE).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    manifest = {
        "artifact": "Roman Urdu Smart Home Submission Review Artifact",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_commands": 6000,
        "semantic_groups": 500,
        "experiment_registry_entries": 58,
        "includes_command_data": True,
        "includes_source_and_analysis_scripts": True,
        "includes_trained_model_binaries": False,
        "public_archive": False,
        "files": files,
    }
    (STAGE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(STAGE.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(STAGE.parent))
    print(json.dumps({
        "directory": str(STAGE),
        "zip": str(ZIP),
        "files": len(files) + 1,
        "zip_bytes": ZIP.stat().st_size,
        "zip_sha256": sha256(ZIP),
    }, indent=2))


if __name__ == "__main__":
    main()
