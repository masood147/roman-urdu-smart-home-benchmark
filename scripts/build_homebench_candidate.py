"""Build and check the five-category Roman Urdu HomeBench candidate CSV."""

import csv
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v1_0"
SOURCE = DATA / "homebench_candidate_scenarios.txt"
OUTPUT = DATA / "homebench_roman_urdu_candidate.csv"
DEV_SOURCE = DATA / "homebench_development_scenarios.txt"
DEV_OUTPUT = DATA / "homebench_roman_urdu_development.csv"
REVIEW_OUTPUT = DATA / "homebench_blind_review.csv"
CATEGORIES = ("VS", "IS", "VM", "IM", "MM")


def parse_operation(spec, devices, locations, capabilities):
    target, action, value, label = (spec.split(":") + ["", "", ""])[:4]
    label = label or "valid"
    action = None if action == "_" else action
    target = None if target == "_" else target
    parameter = int(value) if re.fullmatch(r"-?\d+", value) else value
    parameters = {action.removeprefix("set_"): parameter} if value else {}
    if target is None:
        assert not parameters
        assert label == ("malformed" if action is None else "ambiguous"), spec
    else:
        location = next((loc for loc in locations if target.startswith(loc + "_")), None)
        assert location, spec
        kind = target.removeprefix(location + "_")
        assert kind in capabilities, spec
        if target not in devices:
            expected = "unavailable_device"
        elif action not in capabilities[kind]:
            expected = "unsupported_action"
        else:
            rule = capabilities[kind][action]
            allowed = parameter in rule["values"] if rule else not parameters
            expected = "valid" if allowed else "invalid_parameter"
        assert label == expected, (spec, expected)
    decision = {"valid": "execute", "ambiguous": "clarify"}.get(label, "reject")
    return dict(device_id=target, action=action, parameters=parameters,
                validity=label, decision=decision)


def normalized(text):
    return re.sub(r"[^a-z0-9-]", "", text.casefold())


def load_rows(source, split, target_count, policy, old_text):
    locations = sorted(policy["locations"], key=len, reverse=True)
    devices = {f"{loc}_{kind}" for kind, places in policy["device_locations"].items() for loc in places}
    rows = []
    groups = Counter()
    operations_seen = set()
    text_seen = set()
    atoms = set()
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        category, specs, *variants = line.split("|")
        assert len(variants) == 2, line
        operations = [parse_operation(spec, devices, locations, policy["capabilities"])
                      for spec in specs.split(";")]
        signature = tuple(sorted(json.dumps(op, sort_keys=True) for op in operations))
        atoms.update(signature)
        assert signature not in operations_seen, specs
        operations_seen.add(signature)
        labels = {op["validity"] for op in operations}
        if len(operations) == 1:
            expected_category = "VS" if labels == {"valid"} else "IS"
        else:
            assert len({op["device_id"] for op in operations}) == len(operations), specs
            expected_category = "VM" if labels == {"valid"} else "MM" if "valid" in labels else "IM"
        assert category == expected_category, line
        groups[category] += 1
        prefix = "ru_hb_dev" if split == "development" else "ru_hb"
        group_id = f"{prefix}_{category.lower()}_{groups[category]:02d}"
        for number, text in enumerate(variants, 1):
            key = normalized(text)
            assert key and key not in text_seen and key not in old_text, text
            text_seen.add(key)
            rows.append({
                "command_id": f"{group_id}_{number}",
                "semantic_group_id": group_id,
                "category": category,
                "command_text": text,
                "gold_operations": json.dumps(operations, ensure_ascii=False, separators=(",", ":")),
                "source_type": "ai_authored_synthetic",
                "review_status": "pending_independent_review",
                "split": split,
            })
    assert groups == dict.fromkeys(CATEGORIES, target_count), groups
    return rows, text_seen, atoms


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    policy = json.loads((ROOT / "config" / "virtual_home_v1_0_candidate.json").read_text(encoding="utf-8"))
    with (DATA / "synthetic_commands_v1_0_candidate.csv").open(encoding="utf-8", newline="") as handle:
        old_text = {normalized(row["command_text"]) for row in csv.DictReader(handle)}
    test, test_text, test_atoms = load_rows(SOURCE, "candidate", 10, policy, old_text)
    dev, dev_text, dev_atoms = load_rows(DEV_SOURCE, "development", 2, policy, old_text | test_text)
    assert not test_atoms & dev_atoms, sorted(test_atoms & dev_atoms)
    highest = max(SequenceMatcher(None, a, b, autojunk=False).ratio() for a in dev_text for b in test_text)
    assert highest < 0.90, highest
    review_rows = [
        dict(review_id=f"review_{index:03d}", command_text=row["command_text"],
             naturalness="", reviewer_operations="", decision="", notes="")
        for index, row in enumerate(sorted(test, key=lambda row: normalized(row["command_text"])), 1)
    ]
    if REVIEW_OUTPUT.exists():
        with REVIEW_OUTPUT.open(encoding="utf-8", newline="") as handle:
            current = [(row["review_id"], row["command_text"]) for row in csv.DictReader(handle)]
        expected = [(row["review_id"], row["command_text"]) for row in review_rows]
        if current != expected:
            raise ValueError("Candidate wording changed. Preserve the current review and version the review packet.")
    write_csv(OUTPUT, test)
    write_csv(DEV_OUTPUT, dev)
    if not REVIEW_OUTPUT.exists():
        write_csv(REVIEW_OUTPUT, review_rows)
    print(f"Test candidate: {len(test)} commands; development: {len(dev)} commands.")
    print(f"No shared annotated operations or normalized text across development and candidate. "
          f"Highest cross-split text similarity: {highest:.3f}.")


if __name__ == "__main__":
    main()
