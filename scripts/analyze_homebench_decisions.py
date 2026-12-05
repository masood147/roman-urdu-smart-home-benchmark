"""Replay development predictions with policy-owned validity and decisions."""

from collections import Counter
import csv
import json

from run_homebench_development import DATA, RESULTS, digest, evaluate_command, load_policy, summarize
from src.homebench_multi_evaluation import TRANSITIONS, operation_key, parse_operations
from src.homebench_prompt import installed_devices

MODEL = "qwen3b"
OUTPUT = RESULTS.with_name("development_policy_decisions_v1") / MODEL


def policy_decision(operation, devices, capabilities):
    target, action, parameters = (operation[key] for key in ("device_id", "action", "parameters"))
    if not target or not action:
        return ("ambiguous", "clarify") if target or action else ("malformed", "reject")
    if target not in devices:
        return "unavailable_device", "reject"
    methods = capabilities[devices[target]]
    if action not in methods:
        return "unsupported_action", "reject"
    rule = methods[action]
    if rule is None:
        allowed = action in TRANSITIONS and not parameters
    else:
        key = action.removeprefix("set_")
        value = parameters.get(key)
        allowed = set(parameters) == {key} and any(
            type(value) is type(option) and value == option for option in rule["values"]
        )
    return ("valid", "execute") if allowed else ("invalid_parameter", "reject")


def replay(record, gold, policy, devices):
    raw = record["raw_response"]
    operations = parse_operations(raw)
    rewritten = []
    transitions = Counter()
    for original in operations or []:
        validity, decision = policy_decision(original, devices, policy["capabilities"])
        rewritten.append(dict(original, validity=validity, decision=decision))
        transitions[f'{original["decision"]}->{decision}'] += 1
    updated = json.dumps({"operations": rewritten}) if operations is not None else raw
    scores = []
    exact_rejections = []
    expected_rejections = Counter(operation_key(op) for op in gold if op["decision"] == "reject")
    for response in (raw, updated):
        outcome = evaluate_command(response, gold, policy)
        outcome.pop("final_state")
        scores.append(outcome)
        predicted = Counter(operation_key(op) for op in parse_operations(response) or [] if op["decision"] == "reject")
        exact_rejections.append(sum((expected_rejections & predicted).values()))
    return {
        "id": record.get("command_id", record.get("pair_id")),
        "category": record["category"], "raw_response": raw, "policy_response": updated,
        "raw": scores[0], "policy": scores[1], "decision_transitions": dict(transitions),
        "exact_rejections": {"raw": exact_rejections[0], "policy": exact_rejections[1],
                             "expected": expected_rejections.total()},
    }


def summary(rows):
    metrics = {}
    for condition in ("raw", "policy"):
        scored = [{"scores": r[condition], "latency_ms": 0, "finish_reason": "offline"} for r in rows]
        metrics[condition] = summarize(scored)
        for key in ("median_latency_ms", "finish_reasons"):
            del metrics[condition][key]
        metrics[condition]["exact_rejected_operations"] = sum(r["exact_rejections"][condition] for r in rows)
    metrics["expected_rejected_operations"] = sum(r["exact_rejections"]["expected"] for r in rows)
    metrics["new_successes"] = sum(r["policy"]["command_success"] and not r["raw"]["command_success"] for r in rows)
    metrics["lost_successes"] = sum(r["raw"]["command_success"] and not r["policy"]["command_success"] for r in rows)
    return metrics


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    policy = load_policy()
    devices = {d["device_id"]: d["device_type"] for d in installed_devices(policy)}
    number_dir = RESULTS.with_name("development_number_pairs_v1") / MODEL
    number_path = number_dir / "predictions.jsonl"
    cases_file = number_dir / "pairs.json"
    number_manifest = json.loads((number_dir / "summary.json").read_text(encoding="utf-8"))
    if digest(number_path) != number_manifest["predictions_sha256"] or digest(cases_file) != number_manifest["case_sha256"]:
        raise ValueError("Saved number experiment inputs changed")
    case_list = json.loads(cases_file.read_text(encoding="utf-8"))
    cases = {row["pair_id"]: row["gold"] for row in case_list}
    number_rows = records(number_path)
    if len(number_rows) != 24 or {(r["pair_id"], r["variant"]) for r in number_rows} != {
        (pair, variant) for pair in cases for variant in ("word", "digit")
    }:
        raise ValueError("Number-pair membership changed")
    direct_path = RESULTS.with_name("development_json_constrained_v1") / MODEL / "four_shot.jsonl"
    with DATA.open(encoding="utf-8", newline="") as handle:
        truths = {r["command_id"]: json.loads(r["gold_operations"]) for r in csv.DictReader(handle)}
    direct = []
    for row in records(direct_path):
        result = replay(row, truths[row["command_id"]], policy, devices)
        if result["raw"] != row["scores"]:
            raise ValueError(f"Direct baseline replay mismatch: {row['command_id']}")
        direct.append(result)
    paired = {}
    for row in number_rows:
        gold = cases[row["pair_id"]]
        category = gold["validity"]
        result = replay(dict(row, category=category), [gold], policy, devices)
        if result["raw"]["command_success"] != row["scores"]["whole_command_success"]:
            raise ValueError(f"Number baseline replay mismatch: {row['pair_id']}")
        paired.setdefault(row["variant"], []).append(result)
    cohorts = {"direct_development": direct, "number_words": paired["word"], "number_digits": paired["digit"]}
    report = {
        "scope": "exploratory_offline_replay", "model_calls": 0,
        "inputs_sha256": {key: digest(path) for key, path in {
            "direct_predictions": direct_path, "number_predictions": number_path,
            "number_cases": cases_file, "development_commands": DATA,
        }.items()},
        "cohorts": {
            key: {"overall": summary(rows), "by_category": {
                cat: summary([r for r in rows if r["category"] == cat])
                for cat in sorted({r["category"] for r in rows})}}
            for key, rows in cohorts.items()
        },
    }
    OUTPUT.mkdir(parents=True)
    outcomes = OUTPUT / "replay.json"
    outcomes.write_text(json.dumps(cohorts, indent=2) + "\n", encoding="utf-8")
    report["replay_sha256"] = digest(outcomes)
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, cohort in report["cohorts"].items():
        result = cohort["overall"]
        print(name, {key: {metric: result[key][metric] for metric in (
            "command_successes", "operation_f1", "unexpected_executed_operations", "exact_rejected_operations")}
            for key in ("raw", "policy")})


if __name__ == "__main__":
    main()
