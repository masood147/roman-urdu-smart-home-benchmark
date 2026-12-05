import csv
from pathlib import Path
import tempfile
import unittest

from src.error_analysis import analyze_errors, summarize_errors, write_csv


def record(**changes):
    base = {
        "command_id": "cmd_1", "processing_condition": "C3_normalized_validated",
        "split": "validation", "variation_group_id": "vg_1", "variation_type": "canonical",
        "input_command": "light on kar do", "processed_command": "light on kar do",
        "predicted_intent": "turn_on", "predicted_device": "light",
        "predicted_action": "turn_on", "predicted_parameters": {},
        "interpretation_decision": "candidate", "validity_decision": "ACCEPT",
        "clarification_decision": False, "rejection_decision": False,
        "gold_intent": "turn_on", "gold_device": "light", "gold_action": "turn_on",
        "gold_parameter_name": "", "gold_parameter_value": "", "gold_validity": "valid",
        "gold_expected_response": "execute", "normalization_applied": False,
    }
    return {**base, **changes}


class ErrorAnalysisTests(unittest.TestCase):
    def test_correct_record_has_no_errors(self):
        self.assertEqual(analyze_errors([record()]), [])

    def test_component_errors_are_categorized_independently(self):
        errors = analyze_errors([
            record(predicted_intent="turn_off", predicted_device="fan", predicted_action="turn_off")
        ])
        categories = {item["error_category"] for item in errors}
        self.assertTrue({"incorrect_intent", "wrong_device_selection", "wrong_action"} <= categories)

    def test_parameter_error_is_detected(self):
        errors = analyze_errors([
            record(
                predicted_intent="set_speed", predicted_action="set_speed",
                predicted_parameters={"speed": 3}, gold_intent="set_speed",
                gold_action="set_speed", gold_parameter_name="speed", gold_parameter_value="2",
            )
        ])
        self.assertIn("incorrect_parameter_extraction", {item["error_category"] for item in errors})

    def test_invalid_acceptance_is_detected(self):
        errors = analyze_errors([
            record(
                processing_condition="C1_raw", gold_intent="invalid",
                gold_validity="unsupported_action", gold_expected_response="reject",
                validity_decision="NOT_CHECKED",
            )
        ])
        self.assertIn("invalid_command_acceptance", {item["error_category"] for item in errors})

    def test_clarification_policy_errors_are_distinguished(self):
        unnecessary = record(clarification_decision=True, validity_decision="CLARIFY")
        missed = record(
            command_id="cmd_2", gold_intent="ambiguous", gold_action="",
            gold_validity="ambiguous", gold_expected_response="clarify",
        )
        categories = {item["error_category"] for item in analyze_errors([unnecessary, missed])}
        self.assertIn("unnecessary_clarification", categories)
        self.assertIn("failure_to_clarify_ambiguity", categories)

    def test_normalization_meaning_change_is_paired_and_detected(self):
        raw = record(processing_condition="C1_raw")
        normalized = record(
            processing_condition="C2_normalized", normalization_applied=True,
            predicted_intent="turn_off", predicted_action="turn_off",
        )
        categories = {item["error_category"] for item in analyze_errors([raw, normalized])}
        self.assertIn("normalization_meaning_change", categories)

    def test_summary_counts_by_condition_and_category(self):
        errors = analyze_errors([record(predicted_device="fan")])
        summary = summarize_errors(errors)
        self.assertEqual(summary[0]["count"], 1)
        self.assertEqual(summary[0]["error_category"], "wrong_device_selection")

    def test_csv_writer_handles_populated_and_empty_tables(self):
        errors = analyze_errors([record(predicted_device="fan")])
        with tempfile.TemporaryDirectory() as directory:
            populated = Path(directory) / "errors.csv"
            empty = Path(directory) / "empty.csv"
            write_csv(errors, populated)
            write_csv([], empty)
            with populated.open(encoding="utf-8", newline="") as handle:
                loaded = list(csv.DictReader(handle))
            self.assertEqual(loaded[0]["error_category"], "wrong_device_selection")
            self.assertIn("error_category", empty.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
