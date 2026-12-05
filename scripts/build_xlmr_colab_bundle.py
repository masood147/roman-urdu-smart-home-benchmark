"""Build the minimal de-identified input bundle for the Colab XLM-R run."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs/colab"
FOLDER = OUT_ROOT / "XLMR_Finetune_Input_Bundle"
FILES = {
    ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv": FOLDER / "input/development_commands.csv",
    ROOT / "results/human_external_validation/human_gold_300_all_sensitivity_v1/human_gold_all_annotated_sensitivity.csv": FOLDER / "input/human_gold_300.csv",
    ROOT / "results/human_external_validation/full_operation_300_all_sensitivity_v1/replay.csv": FOLDER / "input/character_replay_300.csv",
    ROOT / "config/virtual_home_v1_0_candidate.json": FOLDER / "input/virtual_home_policy.json",
    ROOT / "scripts/candidate_v2_parameter_extractor.py": FOLDER / "candidate_v2_parameter_extractor.py",
    ROOT / "colab/run_xlmr_full_finetune.py": FOLDER / "run_xlmr_full_finetune.py",
    ROOT / "colab/run_xlmr_multiseed.py": FOLDER / "run_xlmr_multiseed.py",
}


def digest(path: Path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    manifest = {"purpose": "Fine-tuned XLM-R repeated-seed four-head external evaluation", "locked_test_included": False, "files": {}}
    for source, destination in FILES.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        manifest["files"][str(destination.relative_to(FOLDER)).replace("\\", "/")] = {
            "sha256": digest(destination), "bytes": destination.stat().st_size,
        }
    (FOLDER / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    readme = """# XLM-R Fine-Tuning Input Bundle

This bundle contains only the 4,200-command synthetic training partition, the 900-command synthetic validation partition, the frozen de-identified 300-command human gold set, character-system comparison replay, policy, extractor, and fixed runner. The locked synthetic test is not included.

Run the supplied multi-seed Colab notebook. Do not edit hyperparameters after viewing human results. Return the generated `XLMR_Multiseed_Results.zip` to the project for manuscript integration.
"""
    (FOLDER / "README.md").write_text(readme, encoding="utf-8")
    zip_path = OUT_ROOT / "XLMR_Finetune_Input_Bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(FOLDER.rglob("*")):
            if path.is_file(): archive.write(path, arcname=f"XLMR_Finetune_Input_Bundle/{path.relative_to(FOLDER)}")
    notebook = ROOT / "colab/XLMR_Multiseed_External_Evaluation.ipynb"
    package_path = OUT_ROOT / "XLMR_Colab_Experiment_Package.zip"
    with zipfile.ZipFile(package_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(notebook, arcname=notebook.name)
        archive.write(zip_path, arcname=zip_path.name)
    print(json.dumps({
        "input_bundle": str(zip_path), "input_bytes": zip_path.stat().st_size,
        "input_sha256": digest(zip_path), "complete_package": str(package_path),
        "package_bytes": package_path.stat().st_size, "package_sha256": digest(package_path),
    }, indent=2))


if __name__ == "__main__": main()
