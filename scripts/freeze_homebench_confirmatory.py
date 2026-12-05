"""Validate and freeze a second HomeBench benchmark without model inference."""

from collections import Counter
import csv
from difflib import SequenceMatcher
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from build_homebench_candidate import CATEGORIES, normalized, parse_operation, write_csv
from run_homebench_development import (
    DATA, DEMO_IDS, INFERENCE, MODELS, RESULTS, ROOT, SERVER, TEST, digest,
    evaluate_command, load_policy, response_format, system_prompt,
)
from run_homebench_normalization import normalize
from src.homebench_multi_evaluation import operation_key
from src.homebench_prompt import installed_devices

SOURCE = DATA.parent / "homebench_confirmatory_scenarios.txt"
OUTPUT = TEST.parent.parent / "homebench_roman_urdu_confirmatory_freeze_1"
MODEL = "qwen3b"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def signature(operations):
    return tuple(sorted(map(operation_key, operations)))


def main():
    policy = load_policy()
    devices = {d["device_id"]: d["device_type"] for d in installed_devices(policy)}
    locations = sorted(policy["locations"], key=len, reverse=True)
    prior_csv = [DATA, TEST]
    prior_factorial = RESULTS.with_name("development_factorial_v1") / MODEL / "scenarios.json"
    prior_number = RESULTS.with_name("development_number_pairs_v1") / MODEL / "pairs.json"
    previous = [(row["command_text"], json.loads(row["gold_operations"]))
                for path in prior_csv for row in read_csv(path)]
    previous += [(row[key], row["gold"]) for row in json.loads(prior_factorial.read_text(encoding="utf-8"))
                 for key in ("raw_text", "normalized_text")]
    previous += [(row[key], [row["gold"]]) for row in json.loads(prior_number.read_text(encoding="utf-8"))
                 for key in ("word", "digit")]
    historical_text = {normalized(text) for text, _ in previous}
    known = {signature(gold) for _, gold in previous}
    legacy = DATA.parent / "synthetic_commands_v1_0_candidate.csv"
    legacy_text = {normalized(row["command_text"]) for row in read_csv(legacy)}
    rows = []
    counts = Counter()
    highest = 0
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        category, applicability, specs, raw = line.split("|")
        gold = [parse_operation(op, devices, locations, policy["capabilities"]) for op in specs.split(";")]
        valid = sum(op["decision"] == "execute" for op in gold)
        expected = ("VS" if valid else "IS") if len(gold) == 1 else (
            "VM" if valid == len(gold) else "MM" if valid else "IM")
        normalized_text, transformations = normalize(raw)
        if (category != expected or applicability != ("changed" if transformations else "unchanged")
                or len({op["device_id"] for op in gold}) != len(gold)):
            raise ValueError(f"Category, target, or transformation mismatch: {raw}")
        key = signature(gold)
        forms = {normalized(raw), normalized(normalized_text)}
        if key in known or forms & (historical_text | legacy_text):
            raise ValueError(f"Duplicate operation group or wording: {raw}")
        for form in forms:
            ratio = max(SequenceMatcher(None, form, prior, autojunk=False).ratio() for prior in historical_text)
            highest = max(highest, ratio)
        known.add(key)
        historical_text.update(forms)
        if not evaluate_command(json.dumps({"operations": gold}), gold, policy)["command_success"]:
            raise ValueError(f"Gold execution mismatch: {raw}")
        counts[category, applicability] += 1
        group = f"ru_hb_confirm_{len(rows) + 1:03d}"
        rows.append({"command_id": group, "semantic_group_id": group, "category": category,
                     "normalization_applicability": applicability, "command_text": raw,
                     "normalized_text": normalized_text, "transformations": json.dumps(transformations),
                     "gold_operations": json.dumps(gold), "source_type": "ai_authored_synthetic",
                     "review_status": "ai_checked", "split": "test"})
    if counts != {(cat, kind): 5 for cat in CATEGORIES for kind in ("changed", "unchanged")}:
        raise ValueError(f"Unbalanced strata: {counts}")
    if highest >= 0.90:
        raise ValueError(f"Near-duplicate wording reached {highest:.3f}")
    baseline = RESULTS.with_name("development_json_constrained_v1") / MODEL / "summary.json"
    old = json.loads(baseline.read_text(encoding="utf-8"))
    model_path = ROOT / "models/llm" / MODELS[MODEL]
    settings = {"weights_sha256": digest(model_path), "data_sha256": digest(DATA),
                "system_prompt": system_prompt(policy), "response_format": response_format(),
                "inference": INFERENCE, "demonstration_ids": DEMO_IDS}
    if any(old[k] != v for k, v in settings.items()):
        raise ValueError("Model or inference settings drifted")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    protocol = {
        "model": MODEL, "settings": settings, "server_sha256": digest(SERVER),
        "server_settings": {"context": 8192, "slots": 1, "cpu_threads": 6},
        "conditions": ["raw_model", "raw_policy", "normalized_model", "normalized_policy"],
        "primary_metric": "whole_command_success",
        "secondary_metrics": ["operation_f1", "exact_rejected_operations", "unexpected_executed_operations",
                              "commands_with_unexpected_execution"],
        "comparisons": "Paired overall and by category and normalization applicability",
        "identical_text": "Reuse the single model response for both wording conditions.",
        "inference_budget": 75,
        "scope": "AI-authored and AI-checked synthetic scenarios; no independent human review",
        "code_sha256": {p: digest(ROOT / p) for p in (
            "scripts/run_homebench_normalization.py", "src/normalizer.py",
            "scripts/analyze_homebench_decisions.py", "src/homebench_multi_evaluation.py",
            "scripts/run_homebench_development.py", "src/homebench_prompt.py")},
    }
    with TemporaryDirectory(prefix="hb_confirm_", dir=OUTPUT.parent) as directory:
        package = Path(directory) / "freeze"
        package.mkdir()
        test = package / "test_commands.csv"
        write_csv(test, rows)
        protocol_path = package / "protocol.json"
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "test_sha256": digest(test), "protocol_sha256": digest(protocol_path),
            "source_sha256": digest(SOURCE), "commands": len(rows), "independent_scenarios": len(rows),
            "strata": {f"{cat}_{kind}": count for (cat, kind), count in counts.items()},
            "maximum_normalized_character_similarity": highest,
            "prior_inputs_sha256": {path.name: digest(path) for path in (*prior_csv, prior_factorial, prior_number, legacy)},
            "legacy_operations_policy": "Exact wording screened against legacy classification data; constituent operations may recur.",
        }
        (package / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        package.rename(OUTPUT)
    print(f"Froze {len(rows)} scenarios. Maximum normalized similarity: {highest:.3f}. No inference performed.")


if __name__ == "__main__":
    main()
