"""Calibrate action-confidence fallback on groups disjoint from its evaluation groups."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

from run_v1_1_nb_baselines import MultinomialNB, words
from run_v1_1_policy_gate import DATA, POLICY, PREDICTIONS, digest, gate, metric

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/phase2/nb_confidence_gate_v1_1"
FALLBACK_REASONS = {"capability_block", "missing_device_or_action_evidence"}


def normalized_margin(model, text):
    observed = Counter(model.analyzer(text)); scores = []
    for label in model.classes:
        denominator = model.totals[label] + model.alpha * model.vocab_size
        value = math.log(model.docs[label] / model.total_docs)
        value += sum(freq * math.log((model.counts[label][token] + model.alpha) / denominator)
                     for token, freq in observed.items())
        scores.append(value)
    scores.sort(reverse=True)
    return (scores[0] - scores[1]) / max(1, sum(observed.values()))


def apply(row, threshold):
    if row["gate_reason"] in FALLBACK_REASONS and row["action_margin"] < threshold:
        return row["baseline_validity"], "low_confidence_fallback"
    return row["policy_validity"], row["gate_reason"]


def main():
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    with DATA.open(encoding="utf-8", newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    train = [r for r in all_rows if r["split"] == "train"]
    validation = {r["command_id"]: r for r in all_rows if r["split"] == "validation"}
    with PREDICTIONS.open(encoding="utf-8", newline="") as handle:
        fixed = list(csv.DictReader(handle))
    model = MultinomialNB().fit([r["command_text"] for r in train], [r["action"] for r in train], words)
    groups = sorted({r["semantic_group_id"] for r in validation.values()},
                    key=lambda value: hashlib.sha256(("confidence-2026:" + value).encode()).hexdigest())
    calibration_groups, evaluation_groups = set(groups[:25]), set(groups[25:])
    if len(calibration_groups) != 25 or len(evaluation_groups) != 50:
        raise ValueError("Unexpected validation group allocation")
    rows = []
    for prediction in fixed:
        source = validation[prediction["command_id"]]
        action = prediction["word_1_2gram_action"]
        policy_validity, reason = gate(source["command_text"], action,
                                       prediction["word_1_2gram_validity"], policy)
        rows.append({"command_id": source["command_id"], "semantic_group_id": source["semantic_group_id"],
                     "partition": "calibration" if source["semantic_group_id"] in calibration_groups else "evaluation",
                     "gold_validity": source["validity"], "predicted_action": action,
                     "baseline_validity": prediction["word_1_2gram_validity"],
                     "policy_validity": policy_validity, "gate_reason": reason,
                     "action_margin": normalized_margin(model, source["command_text"])})
    calibration = [r for r in rows if r["partition"] == "calibration"]
    evaluation = [r for r in rows if r["partition"] == "evaluation"]
    margins = sorted({r["action_margin"] for r in calibration if r["gate_reason"] in FALLBACK_REASONS})
    candidates = [-1.0] + [(a + b) / 2 for a, b in zip(margins, margins[1:])] + ([margins[-1] + 1e-9] if margins else [])
    trials = []
    gold = [r["gold_validity"] for r in calibration]
    for threshold in candidates:
        predictions = [apply(r, threshold)[0] for r in calibration]
        score = metric(gold, predictions)
        trials.append((score["macro_f1"], score["accuracy"], -threshold, threshold, score))
    _, _, _, threshold, calibration_score = max(trials)
    for row in rows:
        row["confidence_validity"], row["confidence_reason"] = apply(row, threshold)

    def summarize(part):
        gold = [r["gold_validity"] for r in part]
        baseline = [r["baseline_validity"] for r in part]
        policy_pred = [r["policy_validity"] for r in part]
        confidence = [r["confidence_validity"] for r in part]
        return {"commands": len(part), "groups": len({r["semantic_group_id"] for r in part}),
                "baseline": metric(gold, baseline), "policy_gate": metric(gold, policy_pred),
                "confidence_gate": metric(gold, confidence),
                "fallbacks": sum(r["confidence_reason"] == "low_confidence_fallback" for r in part),
                "policy_errors_corrected": sum(p != g and c == g for g, p, c in zip(gold, policy_pred, confidence)),
                "policy_correct_harmed": sum(p == g and c != g for g, p, c in zip(gold, policy_pred, confidence))}

    OUTPUT.mkdir(parents=True, exist_ok=True)
    prediction_path = OUTPUT / "predictions.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    report = {"scope": "development-only group-disjoint confidence calibration and evaluation",
              "protected_test_read": False, "threshold_objective": "calibration macro-F1, then accuracy",
              "threshold": threshold, "fallback_reasons": sorted(FALLBACK_REASONS),
              "calibration": summarize(calibration), "evaluation": summarize(evaluation),
              "calibration_selected_score": calibration_score,
              "group_assignment": "SHA-256 rank with confidence-2026 prefix; 25 calibration, 50 evaluation",
              "source_predictions_sha256": digest(PREDICTIONS), "predictions_sha256": digest(prediction_path),
              "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
