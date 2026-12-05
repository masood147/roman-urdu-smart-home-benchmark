"""Select a deterministic participant- and scenario-balanced 300-command subset."""

from __future__ import annotations

from collections import Counter, deque
import csv
import hashlib
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/human_collection_final_2026_12_02/human_commands_deidentified.csv"
OUTPUT = ROOT / "results/human_external_validation/annotation_subset_300_v1"
SCENARIOS = [f"S{i:02d}" for i in range(1, 11)]
SELECTION_SEED = "human-external-annotation-subset-v1-2026"
PACKAGE_COLUMNS = [
    "annotation_id", "scenario_id", "raw_command_text", "validity", "device_type",
    "location", "action", "parameter_value", "exclude", "exclusion_reason", "notes",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(value: str) -> str:
    return hashlib.sha256(f"{SELECTION_SEED}|{value}".encode()).hexdigest()


class Dinic:
    def __init__(self):
        self.graph: dict[str, list[list]] = {}

    def add(self, left: str, right: str, capacity: int):
        self.graph.setdefault(left, []); self.graph.setdefault(right, [])
        forward = [right, capacity, None]
        backward = [left, 0, forward]
        forward[2] = backward
        self.graph[left].append(forward); self.graph[right].append(backward)

    def flow(self, source: str, sink: str) -> int:
        total = 0
        while True:
            level = {source: 0}; queue = deque([source])
            while queue:
                node = queue.popleft()
                for edge in self.graph[node]:
                    if edge[1] > 0 and edge[0] not in level:
                        level[edge[0]] = level[node] + 1; queue.append(edge[0])
            if sink not in level:
                return total
            progress = {node: 0 for node in self.graph}
            def send(node: str, amount: int) -> int:
                if node == sink:
                    return amount
                while progress[node] < len(self.graph[node]):
                    edge = self.graph[node][progress[node]]
                    if edge[1] > 0 and level.get(edge[0]) == level[node] + 1:
                        pushed = send(edge[0], min(amount, edge[1]))
                        if pushed:
                            edge[1] -= pushed; edge[2][1] += pushed
                            return pushed
                    progress[node] += 1
                return 0
            while True:
                pushed = send(source, 10**9)
                if not pushed:
                    break
                total += pushed


def write_package(path: Path, rows: list[dict], prefix: str, seed: int):
    shuffled = list(rows); random.Random(seed).shuffle(shuffled)
    mapping = []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PACKAGE_COLUMNS); writer.writeheader()
        for index, row in enumerate(shuffled, 1):
            annotation_id = f"{prefix}{index:04d}"
            writer.writerow({
                "annotation_id": annotation_id, "scenario_id": row["scenario_id"],
                "raw_command_text": row["raw_command_text"], "validity": "", "device_type": "",
                "location": "", "action": "", "parameter_value": "", "exclude": "",
                "exclusion_reason": "", "notes": "",
            })
            mapping.append({"annotation_id": annotation_id, "command_id": row["command_id"],
                            "participant_code": row["participant_code"], "source_sheet_row": row["source_sheet_row"]})
    return mapping


def main() -> int:
    if OUTPUT.exists():
        raise SystemExit(f"Output exists; overwrite refused: {OUTPUT}")
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_pair = {(row["participant_code"], row["scenario_id"]): row for row in rows}
    participants = sorted({row["participant_code"] for row in rows})
    if len(participants) != 100:
        raise RuntimeError(f"Expected 100 participants, found {len(participants)}")
    network = Dinic(); source, sink = "SOURCE", "SINK"
    for participant in participants:
        network.add(source, f"P:{participant}", 3)
        available = [scenario for scenario in SCENARIOS if (participant, scenario) in by_pair]
        for scenario in sorted(available, key=lambda item: rank(f"{participant}|{item}")):
            network.add(f"P:{participant}", f"S:{scenario}", 1)
    for scenario in SCENARIOS:
        network.add(f"S:{scenario}", sink, 30)
    achieved = network.flow(source, sink)
    if achieved != 300:
        raise RuntimeError(f"Balanced allocation failed: {achieved}/300")
    selected = []
    for participant in participants:
        node = f"P:{participant}"
        for edge in network.graph[node]:
            if edge[0].startswith("S:") and edge[1] == 0:
                selected.append(by_pair[(participant, edge[0][2:])])
    selected.sort(key=lambda row: row["command_id"])
    participant_counts = Counter(row["participant_code"] for row in selected)
    scenario_counts = Counter(row["scenario_id"] for row in selected)
    if set(participant_counts.values()) != {3} or dict(scenario_counts) != {scenario: 30 for scenario in SCENARIOS}:
        raise RuntimeError("Allocation balance verification failed")
    OUTPUT.mkdir(parents=True)
    subset_path = OUTPUT / "selected_commands_deidentified.csv"
    with subset_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(selected)
    map_a = write_package(OUTPUT / "annotator_A_blind_300.csv", selected, "A", 202631)
    map_b = write_package(OUTPUT / "annotator_B_blind_300.csv", selected, "B", 202632)
    mapping_path = OUTPUT / "annotation_mapping_RESTRICTED.csv"
    with mapping_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["package", "annotation_id", "command_id", "participant_code", "source_sheet_row"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        writer.writerows({"package": "A", **row} for row in map_a)
        writer.writerows({"package": "B", **row} for row in map_b)
    manifest = {
        "selection_id": "human-external-annotation-subset-300-v1",
        "method": "deterministic max-flow allocation using SHA-256-ranked participant-scenario edges; model outputs and errors are not inputs",
        "selection_seed": SELECTION_SEED,
        "source_commands": len(rows), "selected_commands": len(selected),
        "participants": len(participant_counts), "commands_per_participant": dict(sorted(participant_counts.items())),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "source_sha256": digest(SOURCE), "subset_sha256": digest(subset_path),
        "annotator_A_sha256": digest(OUTPUT / "annotator_A_blind_300.csv"),
        "annotator_B_sha256": digest(OUTPUT / "annotator_B_blind_300.csv"),
        "mapping_sha256": digest(mapping_path), "runner_sha256": digest(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_commands": 300, "participants": 100,
                      "participant_count_values": sorted(set(participant_counts.values())),
                      "scenario_counts": dict(sorted(scenario_counts.items())),
                      "subset_sha256": manifest["subset_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
