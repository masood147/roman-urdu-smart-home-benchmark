from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "data" / "v1_2" / "frozen" / "synthetic_v1_2_freeze_1"
RESEARCH = ROOT / "research"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def counter_dict(rows, field):
    return dict(sorted(Counter(row[field] for row in rows).items()))


def duplicate_summary(rows, key_fn):
    buckets = defaultdict(list)
    for row in rows:
        buckets[key_fn(row)].append(row["command_id"])
    groups = {key: ids for key, ids in buckets.items() if key and len(ids) > 1}
    return {
        "duplicate_groups": len(groups),
        "commands_in_duplicate_groups": sum(len(ids) for ids in groups.values()),
        "examples": [{"key": key, "command_ids": ids} for key, ids in list(groups.items())[:20]],
    }


def cross_split_collisions(rows, key_fn):
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = key_fn(row)
        if key:
            buckets[key][row["split"]].append(row["command_id"])
    collisions = {
        key: dict(per_split)
        for key, per_split in buckets.items()
        if len(per_split) > 1
    }
    return {
        "collision_keys": len(collisions),
        "examples": [{"key": key, "splits": value} for key, value in list(collisions.items())[:20]],
    }


def main():
    development_path = FREEZE / "development_commands.csv"
    test_path = FREEZE / "held_out_test_commands.csv"
    manifest_path = FREEZE / "freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = read_csv(development_path) + read_csv(test_path)

    split_rows = {split: [row for row in rows if row["split"] == split] for split in ("train", "validation", "test")}
    split_groups = {split: {row["semantic_group_id"] for row in subset} for split, subset in split_rows.items()}
    group_overlaps = {
        "train_validation": sorted(split_groups["train"] & split_groups["validation"]),
        "train_test": sorted(split_groups["train"] & split_groups["test"]),
        "validation_test": sorted(split_groups["validation"] & split_groups["test"]),
    }

    command_ids = [row["command_id"] for row in rows]
    exact_duplicates = duplicate_summary(rows, lambda row: row["command_text"])
    normalized_duplicates = duplicate_summary(rows, lambda row: normalize(row["command_text"]))
    exact_cross_split = cross_split_collisions(rows, lambda row: row["command_text"])
    normalized_cross_split = cross_split_collisions(rows, lambda row: normalize(row["command_text"]))
    id_duplicates = [item for item, count in Counter(command_ids).items() if count > 1]

    per_split = {}
    for split, subset in split_rows.items():
        per_split[split] = {
            "commands": len(subset),
            "semantic_groups": len(split_groups[split]),
            "commands_per_group": dict(sorted(Counter(row["semantic_group_id"] for row in subset).values() and Counter(Counter(row["semantic_group_id"] for row in subset).values()).items())),
            "validity": counter_dict(subset, "validity"),
            "expected_response": counter_dict(subset, "expected_response"),
            "variation_type": counter_dict(subset, "variation_type"),
            "device_type": counter_dict(subset, "device_type"),
            "action": counter_dict(subset, "action"),
        }

    colloquial = [row for row in rows if row["variation_type"] == "split_specific_colloquial_paraphrase"]
    colloquial_by_split = {split: len([row for row in colloquial if row["split"] == split]) for split in split_rows}
    colloquial_validity = {split: counter_dict([row for row in colloquial if row["split"] == split], "validity") for split in split_rows}

    dev_hash = sha256(development_path)
    test_hash = sha256(test_path)
    audit = {
        "freeze_id": manifest["freeze_id"],
        "commands": len(rows),
        "unique_command_ids": len(set(command_ids)),
        "duplicate_command_ids": id_duplicates,
        "semantic_groups": len({row["semantic_group_id"] for row in rows}),
        "per_split": per_split,
        "semantic_group_overlap": {key: len(value) for key, value in group_overlaps.items()},
        "exact_text_duplicates": exact_duplicates,
        "normalized_text_duplicates": normalized_duplicates,
        "exact_cross_split_collisions": exact_cross_split,
        "normalized_cross_split_collisions": normalized_cross_split,
        "colloquial_paraphrases": {
            "total": len(colloquial),
            "by_split": colloquial_by_split,
            "validity_by_split": colloquial_validity,
        },
        "hash_verification": {
            "development_expected": manifest["development"]["sha256"],
            "development_actual": dev_hash,
            "development_matches": dev_hash == manifest["development"]["sha256"],
            "test_expected": manifest["held_out_test"]["sha256"],
            "test_actual": test_hash,
            "test_matches": test_hash == manifest["held_out_test"]["sha256"],
        },
        "interpretation": {
            "group_isolation_pass": all(len(value) == 0 for value in group_overlaps.values()),
            "cross_split_exact_text_pass": exact_cross_split["collision_keys"] == 0,
            "cross_split_normalized_text_pass": normalized_cross_split["collision_keys"] == 0,
            "id_uniqueness_pass": not id_duplicates,
            "note": "Repeated operation signatures across splits are expected and are not semantic-group leakage; the audit tests group IDs and command text separately.",
        },
    }

    json_path = FREEZE / "integrity_audit.json"
    json_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Frozen v1.2 dataset integrity audit",
        "",
        "This audit reads the frozen CSV files without changing them. It checks hashes, identifiers, split isolation, text collisions, and label distributions.",
        "",
        "## Integrity verdict",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Frozen commands | {len(rows):,} |",
        f"| Unique command IDs | {len(set(command_ids)):,}/{len(rows):,} |",
        f"| Semantic groups | {len({row['semantic_group_id'] for row in rows}):,} |",
        f"| Train–validation group overlap | {len(group_overlaps['train_validation'])} |",
        f"| Train–test group overlap | {len(group_overlaps['train_test'])} |",
        f"| Validation–test group overlap | {len(group_overlaps['validation_test'])} |",
        f"| Exact command-text collisions across splits | {exact_cross_split['collision_keys']} |",
        f"| Normalized command-text collisions across splits | {normalized_cross_split['collision_keys']} |",
        f"| Development SHA-256 matches manifest | {str(dev_hash == manifest['development']['sha256']).lower()} |",
        f"| Held-out test SHA-256 matches manifest | {str(test_hash == manifest['held_out_test']['sha256']).lower()} |",
        "",
        "All four leakage-critical checks pass when their value is zero/true: semantic-group overlap, exact cross-split text, normalized cross-split text, and file hashes.",
        "",
        "## Split and group structure",
        "",
        "| Split | Commands | Semantic groups | Commands/group | Colloquial paraphrases |",
        "|---|---:|---:|---|---:|",
    ]
    for split in ("train", "validation", "test"):
        distribution = per_split[split]["commands_per_group"]
        text = ", ".join(f"{size} commands × {groups} groups" for size, groups in distribution.items())
        lines.append(f"| {split} | {per_split[split]['commands']:,} | {per_split[split]['semantic_groups']} | {text} | {colloquial_by_split[split]} |")

    lines += [
        "",
        "## Validity distribution",
        "",
        "| Validity | Train | Validation | Test |",
        "|---|---:|---:|---:|",
    ]
    validity_labels = sorted({label for split in per_split.values() for label in split["validity"]})
    for label in validity_labels:
        lines.append(f"| `{label}` | {per_split['train']['validity'].get(label, 0)} | {per_split['validation']['validity'].get(label, 0)} | {per_split['test']['validity'].get(label, 0)} |")

    lines += [
        "",
        "## Split-specific colloquial subset",
        "",
        f"The frozen dataset contains {len(colloquial)} split-specific colloquial paraphrases: "
        f"{colloquial_by_split['train']} train, {colloquial_by_split['validation']} validation, and {colloquial_by_split['test']} test.",
        "",
        "| Validity | Train colloquial | Validation colloquial | Test colloquial |",
        "|---|---:|---:|---:|",
    ]
    colloquial_labels = sorted({label for split in colloquial_validity.values() for label in split})
    for label in colloquial_labels:
        lines.append(f"| `{label}` | {colloquial_validity['train'].get(label, 0)} | {colloquial_validity['validation'].get(label, 0)} | {colloquial_validity['test'].get(label, 0)} |")

    lines += [
        "",
        "## Duplicate interpretation",
        "",
        f"Within the full corpus there are {exact_duplicates['duplicate_groups']} exact-text duplicate groups and "
        f"{normalized_duplicates['duplicate_groups']} normalized-text duplicate groups. The publication-critical result is "
        f"that {exact_cross_split['collision_keys']} exact and {normalized_cross_split['collision_keys']} normalized text keys cross split boundaries.",
        "",
        "Repeated device/action/validity signatures are expected because the benchmark intentionally provides multiple wording families. They are not treated as leakage unless semantic-group IDs or command texts cross splits.",
        "",
        "## Limitations of this audit",
        "",
        "- Zero text/group overlap does not prove independence of AI-authored linguistic templates.",
        "- The colloquial subset is synthetic and does not establish real-user representativeness.",
        "- Annotation fields record author/AI review provenance; they must not be described as independent human agreement.",
        "- Semantic similarity beyond the declared group IDs is not automatically equivalent to leakage and requires qualitative review.",
        "",
        f"Machine-readable audit: `{json_path.relative_to(ROOT).as_posix()}`.",
    ]
    md_path = RESEARCH / "v1_2_frozen_dataset_integrity_audit.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md_path)
    print(json_path)


if __name__ == "__main__":
    main()
