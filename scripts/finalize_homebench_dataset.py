"""Check independent review and freeze the approved HomeBench test dataset."""

import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from build_homebench_candidate import DATA, DEV_OUTPUT, OUTPUT, REVIEW_OUTPUT, ROOT, normalized, write_csv


POLICY = ROOT / "config" / "virtual_home_v1_0_candidate.json"
FREEZE = DATA / "frozen" / "homebench_roman_urdu_freeze_1"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def assess(candidate, review):
    expected = sorted(candidate, key=lambda row: normalized(row["command_text"]))
    by_id = {row["review_id"]: row for row in review}
    expected_ids = {f"review_{i:03d}" for i in range(1, len(expected) + 1)}
    if len(by_id) != len(review) or by_id.keys() != expected_ids:
        raise ValueError("Review must contain each original review ID exactly once.")
    issues = {}
    approved = []
    for index, row in enumerate(expected, 1):
        review_id = f"review_{index:03d}"
        feedback = by_id[review_id]
        if feedback["command_text"] != row["command_text"]:
            raise ValueError(f"{review_id}: command text changed in the review sheet.")
        decision = feedback["decision"].strip().casefold()
        if decision != "accept":
            issues[review_id] = decision if decision in {"revise", "drop"} else "pending or invalid decision"
        elif not feedback["reviewer_operations"].strip() or not feedback["naturalness"].strip():
            issues[review_id] = "missing independent annotation or naturalness"
        else:
            approved.append(dict(row, review_status="human_approved", split="test"))
    return approved, issues


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_dataset(destination, approved, review_file, reviewer, review_date):
    if destination.exists():
        raise ValueError(f"Freeze already exists: {destination}")
    with TemporaryDirectory(prefix="homebench_", dir=destination.parent) as staging:
        package = Path(staging) / "freeze"
        package.mkdir()
        test = package / "test_commands.csv"
        write_csv(test, approved)
        manifest = {
            "status": "reviewed_dataset_frozen" if review_file else "ai_checked_dataset_frozen",
            "reviewer": reviewer,
            "review_date": review_date,
            "command_count": len(approved),
            "semantic_group_count": len({row["semantic_group_id"] for row in approved}),
            "category_counts": dict(Counter(row["category"] for row in approved)),
            "independent_human_review": review_file is not None,
            "sha256": {path.name: digest(path) for path in (test, review_file, OUTPUT, DEV_OUTPUT, POLICY) if path},
        }
        (package / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        package.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=REVIEW_OUTPUT)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--freeze-ai-checked", action="store_true")
    parser.add_argument("--reviewer")
    parser.add_argument("--review-date", type=date.fromisoformat)
    args = parser.parse_args()
    try:
        if args.freeze_ai_checked:
            if args.freeze or args.reviewer or args.review_date is None:
                raise ValueError("Use --freeze-ai-checked with --review-date and without human review options.")
            import sys
            sys.path.insert(0, str(ROOT))
            from src.homebench_multi_evaluation import evaluate_command

            candidate = read_csv(OUTPUT)
            development = read_csv(DEV_OUTPUT)
            for row in candidate + development:
                gold = json.loads(row["gold_operations"])
                raw = json.dumps({"operations": gold})
                if not evaluate_command(raw, gold)["command_success"]:
                    raise ValueError(f"Gold verification failed for {row['command_id']}")
            approved = [dict(row, review_status="ai_checked", split="test") for row in candidate]
            freeze_dataset(FREEZE, approved, None, "Codex (AI)", args.review_date.isoformat())
            print(f"Frozen {len(approved)} AI-checked test commands; verified gold on {len(candidate + development)} commands.")
            return 0
        approved, issues = assess(read_csv(OUTPUT), read_csv(args.review))
        print(f"Accepted: {len(approved)}. Outstanding: {len(issues)}.")
        for issue, count in Counter(issues.values()).items():
            print(f"{issue}: {count}")
        for review_id, issue in issues.items():
            if issue != "pending or invalid decision":
                print(f"{review_id}: {issue}")
        if issues:
            return 1
        if args.freeze:
            if not args.reviewer or not args.reviewer.strip() or args.review_date is None:
                raise ValueError("Provide the independent reviewer's name and review date after adjudication.")
            freeze_dataset(FREEZE, approved, args.review, args.reviewer.strip(), args.review_date.isoformat())
            print(f"Frozen dataset: {FREEZE}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
