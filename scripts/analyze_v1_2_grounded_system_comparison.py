"""Paired cluster comparison of grounded character-SVM and Llama pipelines."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SVM = ROOT / "results/phase2/validation_robustness_v1_grounded_char_svm/replay.json"
LLAMA = ROOT / "results/phase2/validation_robustness_v1_llama3b_fixed/replay.json"
OUTPUT = ROOT / "results/phase2/validation_robustness_v1_grounded_system_comparison"
SEED = 20261127


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values, p):
    values = sorted(values); return values[min(len(values) - 1, int(p * len(values)))]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    svm = {r["diagnostic_id"]: r for r in json.loads(SVM.read_text(encoding="utf-8"))}
    llama = {r["diagnostic_id"]: r for r in json.loads(LLAMA.read_text(encoding="utf-8"))}
    if set(svm) != set(llama) or len(svm) != 450:
        raise RuntimeError("Unaligned grounded replays")
    groups = defaultdict(list)
    for command_id, row in svm.items(): groups[row["pair_id"]].append(command_id)
    differences = [sum(int(svm[i]["full_operation_exact"]) - int(llama[i]["full_operation_exact"]) for i in ids) / len(ids) for ids in groups.values()]
    observed = sum(differences) / len(differences)
    rng = random.Random(SEED)
    boot = [sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(20000)]
    perm_rng = random.Random(SEED + 1); exceed = 0
    for _ in range(100000):
        statistic = sum(d if perm_rng.random() < 0.5 else -d for d in differences) / len(differences)
        exceed += abs(statistic) >= abs(observed) - 1e-15
    result = {
        "scope": "paired grounded-system comparison on 75 semantic-group clusters",
        "protected_test_read": False,
        "char_svm_full_operation_accuracy": sum(r["full_operation_exact"] for r in svm.values()) / 450,
        "llama_full_operation_accuracy": sum(r["full_operation_exact"] for r in llama.values()) / 450,
        "accuracy_difference_char_svm_minus_llama": observed,
        "cluster_bootstrap_95_ci": [percentile(boot, 0.025), percentile(boot, 0.975)],
        "paired_group_permutation_p": (exceed + 1) / 100001,
        "char_svm_unsafe_executions": sum(r["unsafe_execute"] for r in svm.values()),
        "llama_unsafe_executions": sum(r["unsafe_execute"] for r in llama.values()),
        "interpretation": "Accuracy and safety form a trade-off; higher SVM accuracy does not imply safer execution.",
    }
    result_path = OUTPUT / "comparison.json"; result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    manifest = {"svm_replay_sha256": digest(SVM), "llama_replay_sha256": digest(LLAMA),
                "comparison_sha256": digest(result_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
