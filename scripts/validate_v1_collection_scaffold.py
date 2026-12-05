"""Validate the empty Phase 2 collection scaffold without creating participant data."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "data" / "v1_0" / "collection_schema.json"
TEMPLATE = ROOT / "data" / "v1_0" / "collection_template.csv"
RAW_SCHEMA = ROOT / "data" / "v1_0" / "raw_collection_schema.json"
RAW_TEMPLATE = ROOT / "data" / "v1_0" / "raw_collection_template.csv"
PROTOCOL = ROOT / "research" / "phase2_v1_0_protocol.md"
CONSENT = ROOT / "research" / "phase2_participant_information_and_consent.md"
MODELS = ROOT / "config" / "model_benchmark_v1_0.json"


def validate() -> list[str]:
    errors: list[str] = []
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    with TEMPLATE.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = list(reader)
    if header != schema["columns"]:
        errors.append("Collection template header does not match schema")
    if rows:
        errors.append("Collection template must remain empty before approved recruitment")
    if schema["status"] != "pre_collection_not_approved":
        errors.append("Pre-collection schema status is unsafe")
    if schema["privacy"]["direct_identifiers_allowed"] is not False:
        errors.append("Direct identifiers must be prohibited")
    raw_schema = json.loads(RAW_SCHEMA.read_text(encoding="utf-8"))
    with RAW_TEMPLATE.open(encoding="utf-8", newline="") as handle:
        raw_reader = csv.reader(handle)
        raw_header = next(raw_reader)
        raw_rows = list(raw_reader)
    if raw_header != raw_schema["columns"]:
        errors.append("Raw collection template header does not match schema")
    if raw_rows:
        errors.append("Raw collection template must remain empty before approved recruitment")
    if raw_schema["status"] != "pre_collection_not_approved":
        errors.append("Raw collection schema status is unsafe")
    if raw_schema["rules"]["gold_labels_allowed"] is not False or raw_schema["rules"]["model_predictions_allowed"] is not False:
        errors.append("Raw collection must not contain gold labels or model predictions")
    protocol = PROTOCOL.read_text(encoding="utf-8").casefold()
    for phrase in ("participant ids are disjoint", "semantic groups are disjoint", "new protected test set"):
        if phrase not in protocol:
            errors.append(f"Protocol missing safeguard: {phrase}")
    consent = CONSENT.read_text(encoding="utf-8").casefold()
    if "do not recruit participants" not in consent:
        errors.append("Consent draft lacks recruitment lock")
    models = json.loads(MODELS.read_text(encoding="utf-8"))
    allowed_model_state = models["status"] == "approved_development_training" and models.get("data_scope") == "researcher-authored controlled synthetic benchmark"
    if not allowed_model_state or models["test_locked"] is not True:
        errors.append("Synthetic model benchmark must be development-approved and test-locked")
    return errors


def main() -> int:
    errors = validate()
    if errors:
        print("Phase 2 scaffold validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Phase 2 scaffold valid: empty collection template, privacy safeguards present, model training blocked, test locked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
