"""Finalize a de-identified gold dataset from two blind annotations and adjudication."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from compare_human_annotations import FIELDS, read_annotation, read_mapping


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotator_a", type=Path)
    parser.add_argument("annotator_b", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("adjudication", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = [item.resolve() for item in (args.annotator_a, args.annotator_b, args.mapping, args.adjudication)]
    a, b, mapping = read_annotation(paths[0]), read_annotation(paths[1]), read_mapping(paths[2])
    a = a.merge(mapping[mapping["package"] == "A"], on="annotation_id", validate="one_to_one")
    b = b.merge(mapping[mapping["package"] == "B"], on="annotation_id", validate="one_to_one")
    merged = a.merge(b, on="command_id", suffixes=("_A", "_B"), validate="one_to_one")
    adjudication = pd.read_csv(paths[3], dtype=str, keep_default_na=False)
    adjudication = adjudication.set_index("command_id", drop=False)
    records = []
    unresolved = []
    for _, row in merged.iterrows():
        record = {
            "command_id": row["command_id"],
            "participant_code": row["participant_code_A"],
            "raw_command_text": row["raw_command_text_A"],
        }
        disagreements = [field for field in FIELDS if row[f"{field}_A"] != row[f"{field}_B"]]
        for field in FIELDS:
            if field not in disagreements:
                record[field] = row[f"{field}_A"]
            elif row["command_id"] in adjudication.index:
                value = str(adjudication.loc[row["command_id"], f"adjudicated_{field}"]).strip()
                if not value:
                    unresolved.append(f"{row['command_id']}:{field}")
                record[field] = value
            else:
                unresolved.append(f"{row['command_id']}:{field}")
                record[field] = ""
        records.append(record)
    if unresolved:
        raise SystemExit(f"Unresolved adjudication fields ({len(unresolved)}): {unresolved[:20]}")
    gold = pd.DataFrame(records)
    if gold["validity"].eq("").any() or gold["exclude"].eq("").any():
        raise SystemExit("Gold validity/exclusion contains blank values")
    retained = gold[gold["exclude"].str.casefold().ne("yes")].copy()
    excluded = gold[gold["exclude"].str.casefold().eq("yes")].copy()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    gold_path = output / "human_gold_deidentified.csv"
    excluded_path = output / "human_gold_excluded.csv"
    retained.to_csv(gold_path, index=False, encoding="utf-8-sig")
    excluded.to_csv(excluded_path, index=False, encoding="utf-8-sig")
    report = {
        "annotated_commands": len(gold),
        "retained_commands": len(retained),
        "excluded_commands": len(excluded),
        "participants": int(retained["participant_code"].nunique()),
        "names_present": False,
        "validity_distribution": retained["validity"].value_counts().sort_index().to_dict(),
        "gold_sha256": digest(gold_path),
        "excluded_sha256": digest(excluded_path),
        "input_hashes": {
            "annotator_A": digest(paths[0]),
            "annotator_B": digest(paths[1]),
            "mapping": digest(paths[2]),
            "adjudication": digest(paths[3]),
        },
        "runner_sha256": digest(Path(__file__)),
    }
    (output / "gold_freeze_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
