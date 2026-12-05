import json
from pathlib import Path
import tempfile
import unittest

from src.dataset_validation import DEFAULT_HOME, PROJECT_ROOT
from src.experiment_runner import CONDITIONS, ExperimentRunner


class ExperimentRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = ExperimentRunner.from_json(DEFAULT_HOME)

    def test_all_conditions_use_the_same_input(self):
        row = {"command_id": "dev_1", "command_text": "lite on krdo", "split": "train"}
        records = self.runner.run_rows([row])
        self.assertEqual(len(records), 3)
        self.assertEqual({record["processing_condition"] for record in records}, set(CONDITIONS))
        self.assertEqual({record["input_command"] for record in records}, {"lite on krdo"})

    def test_c1_and_c2_differ_only_through_preprocessing(self):
        c1 = self.runner.predict_command("lite on krdo", "C1_raw")
        c2 = self.runner.predict_command("lite on krdo", "C2_normalized")
        self.assertEqual(c1["processed_command"], "lite on krdo")
        self.assertEqual(c2["processed_command"], "light on kar do")
        self.assertEqual(c1["interpretation_decision"], "clarify")
        self.assertEqual(c2["interpretation_decision"], "candidate")
        self.assertEqual(c1["validity_decision"], "NOT_CHECKED")
        self.assertEqual(c2["validity_decision"], "NOT_CHECKED")

    def test_c3_blocks_invalid_request_before_execution(self):
        result = self.runner.predict_command(
            "light brightness 150 kar do", "C3_normalized_validated"
        )
        self.assertEqual(result["validity_decision"], "REJECT")
        self.assertFalse(result["execution_outcome"]["attempted"])

    def test_virtual_execution_is_isolated_per_prediction(self):
        first = self.runner.predict_command("light on kar do", "C3_normalized_validated")
        second = self.runner.predict_command("light off kar do", "C3_normalized_validated")
        self.assertEqual(first["execution_outcome"]["state_before"]["power"], "off")
        self.assertEqual(second["execution_outcome"]["state_before"]["power"], "off")

    def test_prediction_output_contains_no_gold_fields(self):
        result = self.runner.predict_command("light on kar do", "C1_raw")
        self.assertFalse(any(key.startswith("gold_") for key in result))
        self.assertNotIn("command_id", result)

    def test_gold_is_attached_only_after_predictions(self):
        row = {
            "command_id": "dev_2",
            "command_text": "light on kar do",
            "split": "validation",
            "canonical_intent": "turn_on",
            "device": "light",
            "action": "turn_on",
            "validity": "valid",
        }
        records = self.runner.run_rows([row])
        self.assertTrue(all(record["gold_intent"] == "turn_on" for record in records))
        self.assertTrue(all(record["command_id"] == "dev_2" for record in records))

    def test_test_split_is_locked_by_default(self):
        row = {"command_id": "held_out", "command_text": "light on", "split": "test"}
        with self.assertRaises(PermissionError):
            self.runner.run_rows([row])

    def test_test_split_requires_explicit_override(self):
        row = {"command_id": "held_out", "command_text": "light on", "split": "test"}
        self.assertEqual(len(self.runner.run_rows([row], allow_test=True)), 3)

    def test_unknown_condition_is_rejected(self):
        with self.assertRaises(ValueError):
            self.runner.predict_command("light on", "unknown")

    def test_experiment_config_records_dataset_and_home_versions(self):
        runner = ExperimentRunner.from_experiment_config(
            PROJECT_ROOT / "config" / "experiment_config.json"
        )
        result = runner.predict_command("light on kar do", "C1_raw")
        self.assertEqual(result["dataset_version"], "pilot-0.2.0")
        self.assertEqual(result["experiment_config_version"], "0.2.0")
        self.assertEqual(result["home_config_version"], "0.1.0")
        self.assertEqual(result["normalization_rule_version"], "pilot-0.2-train-v1")

    def test_experiment_config_matches_implemented_conditions_and_locks_test(self):
        config = json.loads(
            (PROJECT_ROOT / "config" / "experiment_config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(tuple(config["conditions_planned"]), CONDITIONS)
        self.assertEqual(config["held_out_split"], "test")
        self.assertTrue(config["test_locked"])
        self.assertNotIn("test", config["development_splits"])

    def test_jsonl_output_is_reproducible_in_structure(self):
        records = self.runner.run_rows(
            [{"command_id": "dev_3", "command_text": "fan on kar do", "split": "train"}]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            self.runner.save_jsonl(records, path)
            loaded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(loaded), 3)
        self.assertEqual(loaded[0]["command_id"], "dev_3")


if __name__ == "__main__":
    unittest.main()
