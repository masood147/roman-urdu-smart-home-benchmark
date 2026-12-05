"""Evaluate the fixed word-NB plus policy gate on fresh, manually specified paraphrases."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from run_v1_1_nb_baselines import MultinomialNB, words, report
from run_v1_1_policy_gate import DATA, POLICY, digest, gate, metric

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/phase2/nb_fresh_robustness_v1_1"
CASES = (
    ("valid", "turn_on", "Drawing room ki batti jala dena"),
    ("valid", "turn_on", "Sehan wala pankha chalao"),
    ("valid", "set_position", "Study room ka parda aadha khol ke rakhna"),
    ("valid", "set_volume", "Bedroom TV ki awaz 40 kar dena"),
    ("valid", "start_recording", "Main entrance camera se recording shuru karwao"),
    ("ambiguous", "set_speed", "Pankhay ko teen number par kar dena"),
    ("ambiguous", "set_volume", "TV ki awaz das kar do"),
    ("ambiguous", "", "Rasoi ka speaker wala kaam karna"),
    ("ambiguous", "turn_off", "Batti bujha dena"),
    ("ambiguous", "", "Bedroom ka thermostat dekh lena"),
    ("unavailable_device", "turn_on", "Hallway ka fan chala do"),
    ("unavailable_device", "set_temperature", "Kitchen thermostat ko 22 degree karna"),
    ("unavailable_device", "set_channel", "Garage TV par channel 10 laga do"),
    ("unavailable_device", "play", "Back entrance speaker par audio chalao"),
    ("unavailable_device", "start_recording", "Bedroom camera ki recording shuru karo"),
    ("unsupported_action", "set_temperature", "Kitchen light ka temperature 22 kar do"),
    ("unsupported_action", "set_volume", "Garage camera ki awaz 40 set karo"),
    ("unsupported_action", "set_channel", "Patio curtain ka channel 10 karo"),
    ("unsupported_action", "set_brightness", "Study speaker ki brightness 50 karna"),
    ("unsupported_action", "lock", "Living room fan ko lock kar do"),
    ("invalid_parameter", "set_brightness", "Living room light ki brightness 150 kar do"),
    ("invalid_parameter", "set_speed", "Bedroom fan speed zero rakhna"),
    ("invalid_parameter", "set_temperature", "Study thermostat 45 degree par kar do"),
    ("invalid_parameter", "set_volume", "Patio speaker ki volume 120 set karo"),
    ("invalid_parameter", "set_channel", "Dining room TV par channel 10000 lagao"),
    ("malformed", "", "Fan idhar udhar phir kya bas"),
    ("malformed", "", "Batti ka kuch scene samajh nahi"),
    ("malformed", "", "TV wala haan nahi shayad"),
    ("malformed", "", "Camera karna phir rehne do"),
    ("malformed", "", "Parda kuch bhi ulta seedha"),
)


def main():
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    train = [r for r in rows if r["split"] == "train"]
    historical = {" ".join(r["command_text"].casefold().split()) for r in rows}
    if any(" ".join(text.casefold().split()) in historical for _, _, text in CASES):
        raise ValueError("Fresh robustness text overlaps the development file")
    action_model = MultinomialNB().fit([r["command_text"] for r in train], [r["action"] for r in train], words)
    validity_model = MultinomialNB().fit([r["command_text"] for r in train], [r["validity"] for r in train], words)
    records = []
    for index, (gold_validity, gold_action, text) in enumerate(CASES, 1):
        predicted_action = action_model.predict_one(text)
        baseline_validity = validity_model.predict_one(text)
        gated_validity, reason = gate(text, predicted_action, baseline_validity, policy)
        records.append({"command_id": f"fresh_{index:02d}", "command_text": text,
                        "gold_action": gold_action, "gold_validity": gold_validity,
                        "predicted_action": predicted_action, "baseline_validity": baseline_validity,
                        "gated_validity": gated_validity, "gate_reason": reason})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    case_path = OUTPUT / "cases.json"
    case_path.write_text(json.dumps([{"command_id": r["command_id"], "command_text": r["command_text"],
                                      "gold_action": r["gold_action"], "gold_validity": r["gold_validity"]}
                                     for r in records], indent=2) + "\n", encoding="utf-8")
    prediction_path = OUTPUT / "predictions.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0]); writer.writeheader(); writer.writerows(records)
    gold_action = [r["gold_action"] for r in records]
    pred_action = [r["predicted_action"] for r in records]
    gold_validity = [r["gold_validity"] for r in records]
    baseline = [r["baseline_validity"] for r in records]
    gated = [r["gated_validity"] for r in records]
    summary = {"scope": "fresh AI-authored, AI-checked synthetic surface-robustness diagnostic",
               "commands": len(records), "commands_per_validity_class": 5,
               "protected_test_read": False, "model_retrained": False,
               "action": report(gold_action, pred_action), "validity_baseline": metric(gold_validity, baseline),
               "validity_policy_gate": metric(gold_validity, gated),
               "joint_baseline": sum(a == ga and v == gv for a, ga, v, gv in zip(pred_action, gold_action, baseline, gold_validity)) / len(records),
               "joint_policy_gate": sum(a == ga and v == gv for a, ga, v, gv in zip(pred_action, gold_action, gated, gold_validity)) / len(records),
               "cases_sha256": digest(case_path), "predictions_sha256": digest(prediction_path),
               "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"action"}}, indent=2))
    print("action", {k: summary["action"][k] for k in ("accuracy", "macro_f1")})


if __name__ == "__main__": main()
