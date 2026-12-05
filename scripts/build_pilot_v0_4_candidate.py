"""Build inactive v0.4 by adding the approved rejection-coverage groups to v0.3."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "versions" / "pilot_commands_v0_3_candidate.csv"
PROPOSAL = ROOT / "research" / "proposed_v0_3_1_test_group_manifest.csv"
OUTPUT = ROOT / "data" / "versions" / "pilot_commands_v0_4_candidate.csv"
PROFILE = ROOT / "data" / "versions" / "dataset_profile_v0_4_candidate.json"
SPLITS = ROOT / "data" / "versions" / "split_manifest_v0_4_candidate.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    base = read_csv(BASE)
    proposals = read_csv(PROPOSAL)
    fields = list(base[0])
    rows = list(base)
    next_id = len(rows) + 1

    for group in proposals:
        if group["review_status"] != "deferred_not_in_candidate":
            raise ValueError(f"Unexpected proposal status for {group['variation_group_id']}")
        for variant_number in (1, 2, 3):
            malformed = group["validity"] == "malformed"
            variation_type = (
                "malformed_noise" if malformed
                else "canonical" if variant_number == 1
                else "lexical_variant" if variant_number == 2
                else "politeness"
            )
            rows.append(
                {
                    "command_id": f"cmd_{next_id:03d}",
                    "command_text": group[f"command_{variant_number}"],
                    "canonical_intent": "invalid",
                    "device": group["device"],
                    "location": group["location"],
                    "device_id": group["device_id"],
                    "action": group["action"],
                    "parameter_name": group["parameter_name"],
                    "parameter_value": group["parameter_value"],
                    "validity": group["validity"],
                    "ambiguity_type": group["ambiguity_type"],
                    "expected_response": group["expected_response"],
                    "expected_state": group["expected_state"],
                    "variation_group_id": group["variation_group_id"],
                    "variation_type": variation_type,
                    "source_type": "synthetic_manual",
                    "split": group["split"],
                }
            )
            next_id += 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    group_splits: dict[str, str] = {}
    for row in rows:
        group = row["variation_group_id"]
        split = row["split"]
        if group in group_splits and group_splits[group] != split:
            raise ValueError(f"Group {group} crosses splits")
        group_splits[group] = split

    split_counts = Counter(row["split"] for row in rows)
    validity_counts = Counter(row["validity"] for row in rows)
    test_groups = Counter(
        row["validity"]
        for group, split in group_splits.items()
        if split == "test"
        for row in [next(item for item in rows if item["variation_group_id"] == group)]
    )
    profile = {
        "dataset_version": "pilot-0.4.0-candidate",
        "status": "inactive_candidate_pending_researcher_verification",
        "row_count": len(rows),
        "group_count": len(group_splits),
        "split_counts": dict(sorted(split_counts.items())),
        "validity_counts": dict(sorted(validity_counts.items())),
        "test_group_counts_by_validity": dict(sorted(test_groups.items())),
        "base_version": "pilot-0.3.0-candidate",
        "added_groups": [group["variation_group_id"] for group in proposals],
        "added_rows": len(rows) - len(base),
        "held_out_processed": False,
        "candidate_activation_ready": False,
    }
    PROFILE.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    SPLITS.write_text(
        json.dumps(
            {
                "dataset_version": profile["dataset_version"],
                "dataset_sha256": sha256(OUTPUT),
                "group_to_split": dict(sorted(group_splits.items())),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Built {OUTPUT.name}: {len(rows)} rows, {len(group_splits)} groups, "
        f"splits={dict(split_counts)}, test_groups={dict(test_groups)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
