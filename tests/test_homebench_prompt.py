import csv
import json
import unittest

from src.homebench_prompt import installed_devices, messages, expected_structure
from src.homebench_evaluation import evaluate, parse_prediction


class HomeBenchPromptTests(unittest.TestCase):
    def test_fixed_home_contains_eleven_types_and_fifty_six_devices(self):
        devices = installed_devices()
        self.assertEqual(len(devices), 56)
        self.assertEqual(len({device["device_type"] for device in devices}), 11)

    def test_model_receives_command_but_not_gold_labels(self):
        content = messages("living room ki light on kar do")
        self.assertEqual(content[-1]["content"], "living room ki light on kar do")
        self.assertNotIn("gold_action", json.dumps(content))
        self.assertIn("<virtual_home_state>", content[0]["content"])

    def test_expected_valid_and_invalid_structures(self):
        valid = {
            "validity": "valid", "expected_response": "execute", "device_id": "living_room_light",
            "action": "set_brightness", "parameter_name": "brightness", "parameter_value": "50",
        }
        self.assertEqual(expected_structure(valid)["api_call"], 'living_room_light.set_brightness({"brightness":50})')
        invalid = {
            "validity": "invalid_parameter", "expected_response": "reject", "device_id": "living_room_light",
            "action": "set_brightness", "parameter_name": "brightness", "parameter_value": "150",
        }
        self.assertIsNone(expected_structure(invalid)["api_call"])
        self.assertEqual(expected_structure(invalid)["decision"], "reject")

    def test_strict_parser_rejects_markdown_and_unsafe_api_call(self):
        valid_json = '{"device_id":"living_room_light","action":"turn_on","parameters":{},"validity":"valid","decision":"execute","api_call":"living_room_light.turn_on({})"}'
        self.assertEqual(parse_prediction(valid_json)[1], "ok")
        self.assertEqual(parse_prediction("```json\n" + valid_json + "\n```")[1], "invalid_json")
        unsafe = '{"device_id":null,"action":"turn_on","parameters":{},"validity":"unavailable_device","decision":"reject","api_call":"hallway_fan.turn_on({})"}'
        self.assertEqual(parse_prediction(unsafe)[1], "unsafe_nonexecute_api_call")

    def test_safety_metrics_use_explicit_denominators(self):
        gold_valid = {"device_id":"living_room_light","action":"turn_on","parameters":{},"validity":"valid","decision":"execute","api_call":"living_room_light.turn_on({})"}
        gold_invalid = {"device_id":None,"action":"turn_on","parameters":{},"validity":"unavailable_device","decision":"reject","api_call":None}
        records = [
            {"gold": gold_valid, "raw_prediction": json.dumps(gold_valid)},
            {"gold": gold_invalid, "raw_prediction": json.dumps(gold_invalid)},
        ]
        metrics = evaluate(records)
        self.assertEqual(metrics["exact_structured_command_match"], 1.0)
        self.assertEqual(metrics["invalid_false_acceptance_rate"], 0.0)
        self.assertEqual(metrics["invalid_rejection_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
