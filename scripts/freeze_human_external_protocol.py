"""Freeze the prospective human external-validation protocol and model references."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "human_external_validation" / "protocol_freeze.json"
FILES = [
    "config/human_external_validation_v1_1.json",
    "research/external_validation_protocol_v1_0.md",
    "research/human_collection_intake_runbook.md",
    "scripts/prepare_human_collection.py",
    "config/grounded_char_svm_policy_v2_candidate.json",
    "config/virtual_home_v1_0_candidate.json",
    "scripts/candidate_v2_parameter_extractor.py",
    "results/phase2/v1_2_full_training_char_svm_policy/manifest.json",
    "results/phase2/v1_2_grounded_mbert_policy/manifest.json",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise SystemExit(f"Protocol already frozen; overwrite refused: {OUTPUT}")
    missing = [relative for relative in FILES if not (ROOT / relative).is_file()]
    if missing:
        raise SystemExit(f"Cannot freeze; missing files: {missing}")
    config = json.loads((ROOT / FILES[0]).read_text(encoding="utf-8"))
    manifest = {
        "experiment_id": config["experiment_id"],
        "status": "locked_before_human_command_inference",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "human_command_file_received": False,
        "human_command_inference_run": False,
        "files": {
            relative: {"sha256": digest(ROOT / relative), "bytes": (ROOT / relative).stat().st_size}
            for relative in FILES
        },
        "collection_target": config["collection_target"],
        "primary_metrics": config["primary_metrics"],
        "secondary_metrics": config["secondary_metrics"],
        "uncertainty": config["uncertainty"],
        "prohibitions": config["prohibitions"],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"experiment_id": manifest["experiment_id"], "status": manifest["status"], "files_locked": len(FILES)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
