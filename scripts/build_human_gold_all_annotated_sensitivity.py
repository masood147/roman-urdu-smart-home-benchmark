"""Build a transparent all-annotated-command sensitivity set.

The primary analysis continues to honor the prospectively finalized exclusion
field.  This sensitivity set reunites retained and excluded consensus-labelled
commands so that ambiguity/malformed exclusions cannot hide model failures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retained_csv", type=Path)
    parser.add_argument("excluded_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    retained_path = args.retained_csv.resolve()
    excluded_path = args.excluded_csv.resolve()
    retained = pd.read_csv(retained_path, dtype=str, keep_default_na=False)
    excluded = pd.read_csv(excluded_path, dtype=str, keep_default_na=False)
    if set(retained.columns) != set(excluded.columns):
        raise RuntimeError("Retained and excluded schemas differ")

    frame = pd.concat([retained, excluded], ignore_index=True)
    if frame["command_id"].duplicated().any():
        raise RuntimeError("Duplicate command IDs in sensitivity set")
    if len(frame) != 300:
        raise RuntimeError(f"Expected 300 annotated commands, found {len(frame)}")
    frame = frame.sort_values("command_id", kind="stable").reset_index(drop=True)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_path = output / "human_gold_all_annotated_sensitivity.csv"
    frame.to_csv(data_path, index=False, encoding="utf-8-sig")
    report = {
        "analysis_role": "post-hoc sensitivity analysis; primary exclusions remain unchanged",
        "commands": len(frame),
        "participants": int(frame["participant_code"].nunique()),
        "originally_retained": len(retained),
        "originally_excluded": len(excluded),
        "validity_distribution": frame["validity"].value_counts().sort_index().to_dict(),
        "input_hashes": {"retained": digest(retained_path), "excluded": digest(excluded_path)},
        "output_sha256": digest(data_path),
        "runner_sha256": digest(Path(__file__)),
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
