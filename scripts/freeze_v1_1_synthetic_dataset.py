"""Freeze v1.1 and physically isolate its held-out semantic groups."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v1_dataset import validate_file  # noqa: E402

DATA = ROOT / "data" / "v1_1"
CANDIDATE = DATA / "synthetic_commands_v1_1_candidate.csv"
CANDIDATE_MANIFEST = DATA / "synthetic_commands_v1_1_candidate_manifest.json"
OUTPUT = DATA / "frozen" / "synthetic_v1_1_freeze_1"
HASHED_INPUTS = (
    ROOT / "scripts" / "build_v1_1_synthetic_dataset.py",
    ROOT / "data" / "v1_0" / "scenario_bank_500_candidate.csv",
    ROOT / "data" / "v1_0" / "collection_allocation_draft.json",
    ROOT / "data" / "v1_0" / "collection_schema.json",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze() -> dict:
    if OUTPUT.exists():
        raise FileExistsError(f"Freeze exists: {OUTPUT}")
    candidate_manifest = json.loads(CANDIDATE_MANIFEST.read_text(encoding="utf-8"))
    if candidate_manifest.get("commands") != 5500 or candidate_manifest.get("variants_per_group") != 11:
        raise ValueError("Unexpected v1.1 candidate manifest")
    errors = validate_file(CANDIDATE, require_adjudicated=True)
    if errors:
        raise ValueError("Candidate validation failed: " + "; ".join(errors[:10]))
    with CANDIDATE.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle); fields = reader.fieldnames; rows = list(reader)
    development = [r for r in rows if r["split"] in {"train", "validation"}]
    held_out = [r for r in rows if r["split"] == "test"]
    if len(development) != 4675 or len(held_out) != 825:
        raise ValueError("Unexpected split counts")
    dev_groups = {r["semantic_group_id"] for r in development}
    test_groups = {r["semantic_group_id"] for r in held_out}
    if dev_groups & test_groups:
        raise ValueError("Semantic-group leakage")
    OUTPUT.mkdir(parents=True)
    for filename, subset in (("development_commands.csv", development), ("held_out_test_commands.csv", held_out)):
        with (OUTPUT / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(subset)
    manifest = {
        "freeze_id": "synthetic-v1.1-freeze-1", "status": "frozen_development_not_authorized",
        "source_claim": "researcher-authored controlled synthetic benchmark",
        "candidate_csv_sha256": digest(CANDIDATE), "candidate_manifest_sha256": digest(CANDIDATE_MANIFEST),
        "hashed_inputs": {str(p.relative_to(ROOT)): digest(p) for p in HASHED_INPUTS},
        "development": {"file": "development_commands.csv", "sha256": digest(OUTPUT / "development_commands.csv"),
                        "commands": len(development), "groups": len(dev_groups),
                        "split_counts": {s: sum(r["split"] == s for r in development) for s in ("train", "validation")}},
        "held_out_test": {"file": "held_out_test_commands.csv", "sha256": digest(OUTPUT / "held_out_test_commands.csv"),
                          "commands": len(held_out), "groups": len(test_groups), "locked": True,
                          "single_final_run_authorized": False},
        "model_training_authorized": False, "post_test_tuning_prohibited": True,
    }
    (OUTPUT / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = freeze()
    print(f"Created {result['freeze_id']}: {result['development']['commands']} development; "
          f"{result['held_out_test']['commands']} held-out.")
