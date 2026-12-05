import unittest

from src.evaluation import evaluate, evaluate_group, normalization_change_metrics


def record(**changes):
    base = {
        "command_id": "cmd_x",
        "processing_condition": "C3_normalized_validated",
        "predicted_intent": "turn_on",
        "predicted_device": "light",
        "predicted_action": "turn_on",
        "predicted_parameters": {},
        "interpretation_decision": "candidate",
        "validity_decision": "ACCEPT",
        "clarification_decision": False,
        "rejection_decision": False,
        "execution_outcome": {"success": True},
        "latency_ns": 100,
        "gold_intent": "turn_on",
        "gold_device": "light",
        "gold_action": "turn_on",
        "gold_parameter_name": "",
        "gold_parameter_value": "",
        "gold_validity": "valid",
        "gold_expected_response": "execute",
        "variation_type": "canonical",
        "normalization_applied": False,
    }
    return {**base, **changes}


def metric_value(metrics, name):
    return next(item for item in metrics if item["metric"] == name)


class EvaluationTests(unittest.TestCase):
    def test_perfect_valid_record_has_perfect_component_metrics(self):
        metrics = evaluate_group([record()])
        for name in (
            "intent_precision", "intent_recall", "device_precision", "device_recall",
            "exact_structured_action_match", "valid_execution_success_rate",
        ):
            self.assertEqual(metric_value(metrics, name)["value"], 1.0)

    def test_undefined_metric_uses_null_value(self):
        metrics = evaluate_group([record(gold_parameter_name="", predicted_parameters={})])
        parameter = metric_value(metrics, "parameter_precision")
        self.assertEqual(parameter["denominator"], 0)
        self.assertIsNone(parameter["value"])

    def test_parameter_precision_and_recall_use_name_value_pairs(self):
        rows = [
            record(
                predicted_intent="set_speed", predicted_action="set_speed",
                predicted_parameters={"speed": 2}, gold_intent="set_speed",
                gold_action="set_speed", gold_parameter_name="speed", gold_parameter_value="2",
            ),
            record(
                command_id="cmd_y", predicted_intent="set_speed", predicted_action="set_speed",
                predicted_parameters={"speed": 3}, gold_intent="set_speed",
                gold_action="set_speed", gold_parameter_name="speed", gold_parameter_value="2",
            ),
        ]
        metrics = evaluate_group(rows)
        self.assertEqual(metric_value(metrics, "parameter_precision")["value"], 0.5)
        self.assertEqual(metric_value(metrics, "parameter_recall")["value"], 0.5)

    def test_invalid_candidate_counts_as_false_acceptance_for_c1(self):
        row = record(
            processing_condition="C1_raw", gold_intent="invalid",
            gold_validity="invalid_parameter", gold_expected_response="reject",
            execution_outcome={"success": False}, validity_decision="NOT_CHECKED",
        )
        metric = metric_value(evaluate_group([row]), "invalid_false_acceptance_rate")
        self.assertEqual(metric["numerator"], 1)
        self.assertEqual(metric["value"], 1.0)

    def test_c3_rejection_is_not_false_acceptance(self):
        row = record(
            gold_intent="invalid", gold_validity="unsupported_action",
            gold_expected_response="reject", validity_decision="REJECT",
            rejection_decision=True, execution_outcome={"attempted": False},
        )
        metrics = evaluate_group([row])
        self.assertEqual(metric_value(metrics, "invalid_false_acceptance_rate")["value"], 0.0)
        self.assertEqual(metric_value(metrics, "rejection_accuracy")["value"], 1.0)

    def test_clarification_precision_and_recall(self):
        correct = record(
            gold_intent="ambiguous", gold_action="", gold_validity="ambiguous",
            gold_expected_response="clarify", clarification_decision=True,
            validity_decision="CLARIFY", execution_outcome={"attempted": False},
        )
        unnecessary = record(
            command_id="cmd_y", clarification_decision=True,
            validity_decision="CLARIFY", execution_outcome={"attempted": False},
        )
        metrics = evaluate_group([correct, unnecessary])
        self.assertEqual(metric_value(metrics, "clarification_precision")["value"], 0.5)
        self.assertEqual(metric_value(metrics, "clarification_recall")["value"], 1.0)

    def test_normalization_harm_is_detected_from_paired_predictions(self):
        raw = record(processing_condition="C1_raw", normalization_applied=False)
        normalized = record(
            processing_condition="C2_normalized", normalization_applied=True,
            predicted_action="turn_off", predicted_intent="turn_off",
        )
        metrics = normalization_change_metrics([raw, normalized])
        self.assertEqual(metric_value(metrics, "normalization_prediction_change_rate")["value"], 1.0)
        self.assertEqual(metric_value(metrics, "normalization_induced_meaning_error_rate")["value"], 1.0)

    def test_evaluate_returns_condition_and_category_breakdowns(self):
        result = evaluate([record()])
        condition = result["conditions"]["C3_normalized_validated"]
        self.assertIn("valid", condition["by_validity"])
        self.assertIn("canonical", condition["by_variation_type"])
        self.assertEqual(result["record_count"], 1)


if __name__ == "__main__":
    unittest.main()
