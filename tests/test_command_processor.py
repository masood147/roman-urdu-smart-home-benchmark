import unittest

from src.command_processor import RawRuleBasedProcessor, StructuredCommandInterpreter
from src.dataset_validation import DEFAULT_HOME


CANDIDATE_HOME = "config/versions/virtual_home_v0_2_candidate.json"


class RawRuleBasedProcessorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = RawRuleBasedProcessor.from_json(DEFAULT_HOME)

    def test_parses_canonical_power_command(self):
        result = self.processor.process("light on kar do")
        self.assertEqual(result["decision"], "candidate")
        self.assertEqual(result["device_type"], "light")
        self.assertEqual(result["device_id"], "living_room_light")
        self.assertEqual(result["action"], "turn_on")
        self.assertEqual(result["validity_decision"], "not_checked")

    def test_parses_numeric_parameter_without_validating_range(self):
        result = self.processor.process("light brightness 150 kar do")
        self.assertEqual(result["decision"], "candidate")
        self.assertEqual(result["action"], "set_brightness")
        self.assertEqual(result["parameters"], {"brightness": 150})
        self.assertEqual(result["validity_decision"], "not_checked")

    def test_unavailable_device_is_parsed_but_not_validated(self):
        result = self.processor.process("heater on kar do")
        self.assertEqual(result["decision"], "candidate")
        self.assertEqual(result["device_type"], "heater")
        self.assertIsNone(result["device_id"])
        self.assertEqual(result["action"], "turn_on")

    def test_unsupported_action_is_parsed_but_not_validated(self):
        result = self.processor.process("light temperature 24 kar do")
        self.assertEqual(result["decision"], "candidate")
        self.assertEqual(result["action"], "set_temperature")
        self.assertEqual(result["parameters"], {"temperature": 24})

    def test_vague_action_requests_clarification(self):
        result = self.processor.process("fan adjust kar do")
        self.assertEqual(result["decision"], "clarify")
        self.assertEqual(result["reason"], "unclear_action")

    def test_missing_device_requests_clarification(self):
        result = self.processor.process("on kar do")
        self.assertEqual(result["decision"], "clarify")
        self.assertEqual(result["reason"], "missing_device")

    def test_missing_parameter_requests_clarification(self):
        result = self.processor.process("light brightness kar do")
        self.assertEqual(result["decision"], "clarify")
        self.assertEqual(result["reason"], "missing_parameter")

    def test_raw_string_parameter_is_preserved_for_later_validation(self):
        result = self.processor.process("light brightness tez kar do")
        self.assertEqual(result["decision"], "candidate")
        self.assertEqual(result["parameters"], {"brightness": "tez"})

    def test_conflicting_actions_request_clarification(self):
        result = self.processor.process("light on off kar do")
        self.assertEqual(result["decision"], "clarify")
        self.assertEqual(result["reason"], "conflicting_actions")

    def test_malformed_input_is_rejected_linguistically(self):
        result = self.processor.process("???")
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["reason"], "empty_or_malformed_input")

    def test_raw_baseline_does_not_correct_device_spelling(self):
        result = self.processor.process("lite on kar do")
        self.assertFalse(result["normalization_applied"])
        self.assertEqual(result["decision"], "clarify")
        self.assertEqual(result["reason"], "missing_device")

    def test_raw_baseline_does_not_correct_action_spelling(self):
        result = self.processor.process("light bnd krdo")
        self.assertFalse(result["normalization_applied"])
        self.assertEqual(result["decision"], "clarify")
        self.assertEqual(result["reason"], "missing_action")

    def test_raw_contract_preserves_original_as_processed_command(self):
        result = self.processor.process("Light ON kar do")
        self.assertEqual(result["original_command"], "Light ON kar do")
        self.assertEqual(result["processed_command"], "Light ON kar do")
        self.assertFalse(result["normalization_applied"])
        self.assertEqual(result["transformations"], [])
        self.assertEqual(result["candidate_execution_status"], "candidate_for_validation")

    def test_shared_interpreter_accepts_preprocessed_text_with_audit_trail(self):
        interpreter = StructuredCommandInterpreter.from_json(DEFAULT_HOME)
        transformations = [
            {"rule_id": "example_only", "source": "lite", "target": "light"}
        ]
        result = interpreter.interpret(
            "lite on kar do", "light on kar do", transformations
        )
        self.assertEqual(result["original_command"], "lite on kar do")
        self.assertEqual(result["processed_command"], "light on kar do")
        self.assertTrue(result["normalization_applied"])
        self.assertEqual(result["transformations"], transformations)
        self.assertEqual(result["device_type"], "light")
        self.assertEqual(result["action"], "turn_on")

    def test_shared_interpreter_defensively_copies_transformations(self):
        interpreter = StructuredCommandInterpreter.from_json(DEFAULT_HOME)
        transformations = [{"rule_id": "example_only"}]
        result = interpreter.interpret("light on", "light on", transformations)
        transformations[0]["rule_id"] = "changed_after_call"
        self.assertEqual(result["transformations"][0]["rule_id"], "example_only")


class MultiDeviceLocationResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = RawRuleBasedProcessor.from_json(CANDIDATE_HOME)

    def test_location_resolves_one_light(self):
        result = self.processor.process("living room light brightness 90 kar do")
        self.assertEqual(result["device_id"], "living_room_light")
        self.assertEqual(result["parameters"], {"brightness": 90})
        self.assertEqual(result["decision"], "candidate")

    def test_parameter_is_retained_when_device_is_missing(self):
        result = self.processor.process("brightness 50 kar do")
        self.assertEqual(result["decision"], "clarify")
        self.assertEqual(result["reason"], "missing_device")
        self.assertEqual(result["parameters"], {"brightness": 50})


if __name__ == "__main__":
    unittest.main()

