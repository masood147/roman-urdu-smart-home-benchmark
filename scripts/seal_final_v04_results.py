"""Hash and seal the completed single-use v0.4 final outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "final" / "pilot_v0_4_freeze_1"
AUTHORIZATION = ROOT / "data" / "versions" / "final_test_authorization_v0_4.json"
OUTPUT = RESULTS / "integrity_manifest.json"
FILES = ["predictions.jsonl", "metrics.json", "errors.csv", "error_summary.csv", "run_manifest.json"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    authorization = json.loads(AUTHORIZATION.read_text(encoding="utf-8"))
    if authorization.get("consumed") is not True:
        raise SystemExit("Cannot seal results before authorization is consumed")
    files = {}
    for name in FILES:
        path = RESULTS / name
        if not path.is_file():
            raise SystemExit(f"Missing final output: {name}")
        files[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    manifest = {
        "seal_id": "pilot-v0.4.0-final-results-seal-1",
        "freeze_id": "pilot-v0.4.0-candidate-freeze-1",
        "activation_id": "pilot-v0.4.0-activation-1",
        "authorization_id": authorization["authorization_id"],
        "authorization_consumed": True,
        "post_test_tuning_prohibited": True,
        "files": files,
    }
    OUTPUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Sealed {len(files)} final outputs: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
