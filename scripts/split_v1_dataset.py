"""Create deterministic participant/group/lineage-disjoint v1.0 splits."""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_v1_dataset import ROOT, SCHEMA, validate_file


class DisjointSet:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, first: str, second: str) -> None:
        first_root, second_root = self.find(first), self.find(second)
        if first_root != second_root:
            self.parent[second_root] = first_root


def node(kind: str, value: str) -> str:
    return f"{kind}:{value}"


def assign_splits(rows: list[dict[str, str]], seed: int = 2026) -> tuple[list[dict[str, str]], dict]:
    if any(row["split"] not in {"", "unassigned"} for row in rows):
        raise ValueError("Input rows must be unassigned before split construction")
    dsu = DisjointSet()
    for row in rows:
        keys = [node("group", row["semantic_group_id"]), node("lineage", row["source_lineage"])]
        if row["participant_id"]:
            keys.append(node("participant", row["participant_id"]))
        for key in keys[1:]:
            dsu.union(keys[0], key)

    components: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        root = dsu.find(node("group", row["semantic_group_id"]))
        components[root].append(index)

    total = len(rows)
    targets = {"train": round(total * 0.70), "validation": round(total * 0.15)}
    targets["test"] = total - targets["train"] - targets["validation"]
    rng = random.Random(seed)
    component_items = list(components.items())
    rng.shuffle(component_items)
    component_items.sort(key=lambda item: len(item[1]), reverse=True)

    assigned_counts = Counter()
    assigned_validity: dict[str, Counter] = {split: Counter() for split in targets}
    global_validity = Counter(row["validity"] for row in rows)
    assignments: dict[str, str] = {}
    for root, indexes in component_items:
        component_validity = Counter(rows[index]["validity"] for index in indexes)
        best_split = None
        best_score = None
        for split in ("train", "validation", "test"):
            projected = assigned_counts[split] + len(indexes)
            size_penalty = abs(projected - targets[split]) / max(targets[split], 1)
            overflow_penalty = max(0, projected - targets[split]) / max(targets[split], 1) * 3
            validity_penalty = 0.0
            for label, total_label in global_validity.items():
                desired = total_label * targets[split] / total
                projected_label = assigned_validity[split][label] + component_validity[label]
                validity_penalty += abs(projected_label - desired) / max(desired, 1)
            score = size_penalty + overflow_penalty + 0.08 * validity_penalty
            if best_score is None or score < best_score:
                best_score, best_split = score, split
        assignments[root] = best_split
        assigned_counts[best_split] += len(indexes)
        assigned_validity[best_split].update(component_validity)

    output = [dict(row) for row in rows]
    for root, indexes in components.items():
        for index in indexes:
            output[index]["split"] = assignments[root]

    manifest = {
        "algorithm": "connected_components_greedy_v1",
        "seed": seed,
        "row_count": total,
        "component_count": len(components),
        "target_counts": targets,
        "actual_counts": dict(Counter(row["split"] for row in output)),
        "validity_by_split": {
            split: dict(Counter(row["validity"] for row in output if row["split"] == split))
            for split in ("train", "validation", "test")
        },
    }
    return output, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    pre_errors = validate_file(args.input, require_adjudicated=True)
    leakage_only = [error for error in pre_errors if "crosses splits" in error]
    other_errors = [error for error in pre_errors if error not in leakage_only]
    if other_errors:
        raise SystemExit("Input validation failed:\n- " + "\n- ".join(other_errors))
    with args.input.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output, manifest = assign_splits(rows, args.seed)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema["columns"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    errors = validate_file(args.output, require_adjudicated=True)
    if errors:
        args.output.unlink(missing_ok=True)
        raise SystemExit("Generated split failed validation:\n- " + "\n- ".join(errors))
    manifest["dataset_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Created disjoint split: {manifest['actual_counts']}; components={manifest['component_count']}; seed={args.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
