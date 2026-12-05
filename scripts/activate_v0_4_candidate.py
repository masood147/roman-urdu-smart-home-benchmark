"""Activate the frozen v0.4 candidate while keeping held-out testing locked."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "data" / "versions" / "freeze_manifest_v0_4_candidate.json"
OUTPUT = ROOT / "data" / "versions" / "activation_record_v0_4.json"
APPROVAL = (
    "I approve freeze `pilot-v0.4.0-candidate-freeze-1` as the candidate dataset "
    "for the controlled pilot, with the documented synthetic-data and annotation limitations."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze["freeze_id"] != "pilot-v0.4.0-candidate-freeze-1":
        raise SystemExit("Unexpected freeze ID")
    if freeze["held_out_test_processed"]:
        raise SystemExit("Activation refused: freeze reports held-out processing")
    for relative, metadata in freeze["files"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != metadata["sha256"]:
            raise SystemExit(f"Activation refused: frozen hash mismatch for {relative}")

    record = {
        "activation_id": "pilot-v0.4.0-activation-1",
        "activated_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_id": freeze["freeze_id"],
        "freeze_manifest_sha256": sha256(FREEZE),
        "dataset_version": freeze["dataset_version"],
        "approval_text": APPROVAL,
        "approval_source": "researcher_explicit_chat_authorization",
        "candidate_activation_authorized": True,
        "held_out_test_processed": False,
        "final_experiment_authorized": False,
        "status": "active_for_controlled_pilot_test_locked",
    }
    OUTPUT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Activated pilot-v0.4.0 for controlled pilot; held-out test remains locked and unauthorized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
