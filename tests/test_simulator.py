import unittest
from pathlib import Path

from src.dataset_validation import DEFAULT_HOME
from src.simulator import ConfigurationError, SmartHomeSimulator


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.simulator = SmartHomeSimulator.from_json(DEFAULT_HOME)

    def test_lists_configured_devices(self):
        ids = {device["device_id"] for device in self.simulator.list_devices()}
        self.assertEqual(
            ids,
            {"living_room_light", "bedroom_fan", "kitchen_plug", "drawing_room_curtain"},
        )

    def test_turn_on_changes_only_requested_device(self):
        all_before = self.simulator.get_state()
        result = self.simulator.execute("living_room_light", "turn_on")
        self.assertTrue(result["success"])
        self.assertEqual(result["state_after"]["power"], "on")
        self.assertEqual(self.simulator.get_state("bedroom_fan"), all_before["bedroom_fan"])

    def test_parameter_action_updates_state(self):
        result = self.simulator.execute(
            "living_room_light", "set_brightness", {"brightness": 70}
        )
        self.assertTrue(result["success"])
        self.assertEqual(self.simulator.get_state("living_room_light")["brightness"], 70)

    def test_reset_restores_initial_state(self):
        self.simulator.execute("bedroom_fan", "turn_on")
        self.simulator.execute("bedroom_fan", "set_speed", {"speed": 3})
        self.simulator.reset()
        self.assertEqual(self.simulator.get_state("bedroom_fan"), {"power": "off", "speed": 1})

    def test_unknown_device_is_rejected_without_state_change(self):
        before = self.simulator.get_state()
        result = self.simulator.execute("bedroom_ac", "turn_on")
        self.assertFalse(result["success"])
        self.assertEqual(result["reason"], "unavailable_device")
        self.assertEqual(self.simulator.get_state(), before)

    def test_unsupported_action_is_rejected_without_state_change(self):
        before = self.simulator.get_state("living_room_light")
        result = self.simulator.execute(
            "living_room_light", "set_temperature", {"temperature": 24}
        )
        self.assertFalse(result["success"])
        self.assertEqual(result["reason"], "unsupported_action")
        self.assertEqual(self.simulator.get_state("living_room_light"), before)

    def test_out_of_range_parameter_is_rejected_without_state_change(self):
        before = self.simulator.get_state("living_room_light")
        result = self.simulator.execute(
            "living_room_light", "set_brightness", {"brightness": 150}
        )
        self.assertFalse(result["success"])
        self.assertEqual(result["reason"], "invalid_parameter_range")
        self.assertEqual(result["parameters"], {"brightness": 150})
        self.assertEqual(self.simulator.get_state("living_room_light"), before)

    def test_wrong_parameter_type_is_rejected(self):
        result = self.simulator.execute(
            "bedroom_fan", "set_speed", {"speed": "tez"}
        )
        self.assertFalse(result["success"])
        self.assertEqual(result["reason"], "invalid_parameter_type")

    def test_missing_and_extra_parameters_are_rejected(self):
        missing = self.simulator.execute("bedroom_fan", "set_speed")
        extra = self.simulator.execute("bedroom_fan", "turn_on", {"speed": 2})
        self.assertEqual(missing["reason"], "missing_parameter")
        self.assertEqual(extra["reason"], "unexpected_parameter")

    def test_returned_state_cannot_mutate_simulator(self):
        external_state = self.simulator.get_state("kitchen_plug")
        external_state["power"] = "on"
        self.assertEqual(self.simulator.get_state("kitchen_plug")["power"], "off")

    def test_invalid_configuration_is_rejected(self):
        duplicate_config = {
            "devices": [
                {
                    "device_id": "same",
                    "device_type": "light",
                    "location": "one",
                    "initial_state": {"power": "off"},
                    "supported_actions": {"turn_on": {}},
                },
                {
                    "device_id": "same",
                    "device_type": "fan",
                    "location": "two",
                    "initial_state": {"power": "off"},
                    "supported_actions": {"turn_on": {}},
                },
            ]
        }
        with self.assertRaises(ConfigurationError):
            SmartHomeSimulator(duplicate_config)

    def test_empty_device_type_or_location_is_rejected(self):
        for field in ("device_type", "location"):
            device = {
                "device_id": "device",
                "device_type": "light",
                "location": "room",
                "initial_state": {"power": "off"},
                "supported_actions": {"turn_on": {}},
            }
            device[field] = ""
            with self.subTest(field=field), self.assertRaises(ConfigurationError):
                SmartHomeSimulator({"devices": [device]})

    def test_non_boolean_availability_is_rejected(self):
        device = {
            "device_id": "device",
            "device_type": "light",
            "location": "room",
            "available": "yes",
            "initial_state": {"power": "off"},
            "supported_actions": {"turn_on": {}},
        }
        with self.assertRaises(ConfigurationError):
            SmartHomeSimulator({"devices": [device]})

    def test_power_action_requires_compatible_power_state(self):
        device = {
            "device_id": "device",
            "device_type": "light",
            "location": "room",
            "initial_state": {"brightness": 50},
            "supported_actions": {"turn_on": {}},
        }
        with self.assertRaises(ConfigurationError):
            SmartHomeSimulator({"devices": [device]})

    def test_unknown_parameter_free_transition_is_rejected(self):
        device = {
            "device_id": "device",
            "device_type": "light",
            "location": "room",
            "initial_state": {"power": "off"},
            "supported_actions": {"blink": {}},
        }
        with self.assertRaises(ConfigurationError):
            SmartHomeSimulator({"devices": [device]})

    def test_parameter_action_requires_compatible_initial_state(self):
        base = {
            "device_id": "device",
            "device_type": "light",
            "location": "room",
            "supported_actions": {
                "set_brightness": {
                    "parameter": "brightness", "type": "integer",
                    "minimum": 0, "maximum": 100,
                }
            },
        }
        for state in ({}, {"brightness": "50"}, {"brightness": 150}):
            with self.subTest(state=state), self.assertRaises(ConfigurationError):
                SmartHomeSimulator({"devices": [{**base, "initial_state": state}]})

    def test_candidate_multi_device_home_is_valid_and_isolated(self):
        candidate = SmartHomeSimulator.from_json(
            PROJECT_ROOT / "config" / "versions" / "virtual_home_v0_2_candidate.json"
        )
        ids = {device["device_id"] for device in candidate.list_devices()}
        self.assertTrue({"living_room_light", "bedroom_light"} <= ids)
        self.assertTrue({"bedroom_fan", "living_room_fan"} <= ids)
        candidate.execute("bedroom_light", "turn_on")
        self.assertEqual(candidate.get_state("bedroom_light")["power"], "on")
        self.assertEqual(candidate.get_state("living_room_light")["power"], "off")


if __name__ == "__main__":
    unittest.main()

