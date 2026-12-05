import unittest

from src.leakage_audit import audit_records, fold_surface_template


class LeakageAuditTests(unittest.TestCase):
    def test_surface_folding_detects_slot_equivalent_templates(self):
        first = fold_surface_template("livingroom light brightness 20 krdo")
        second = fold_surface_template("bed room fan brightness 90 kar do")
        self.assertEqual(first, second)

    def test_group_crossing_split_is_critical(self):
        report = audit_records([
            {"variation_group_id": "vg_1", "command_text": "a", "split": "train"},
            {"variation_group_id": "vg_1", "command_text": "b", "split": "test"},
        ])
        self.assertFalse(report["passes_hard_leakage_gate"])
        self.assertTrue(any(item["type"] == "variation_group_crosses_splits" for item in report["findings"]))

    def test_exact_command_crossing_split_is_critical(self):
        report = audit_records([
            {"variation_group_id": "vg_1", "command_text": "same", "split": "train"},
            {"variation_group_id": "vg_2", "command_text": "same", "split": "validation"},
        ])
        self.assertFalse(report["passes_hard_leakage_gate"])

    def test_template_overlap_is_warning_not_hard_failure(self):
        report = audit_records([
            {"variation_group_id": "vg_1", "command_text": "living room light on kar do", "split": "train"},
            {"variation_group_id": "vg_2", "command_text": "bedroom fan on kar do", "split": "test"},
        ])
        self.assertTrue(report["passes_hard_leakage_gate"])
        self.assertTrue(any(item["type"] == "surface_template_crosses_splits" for item in report["findings"]))

    def test_source_lineage_crossing_split_is_high_severity(self):
        report = audit_records([
            {"variation_group_id": "vg_1", "lineage_key": "source", "command_text": "a", "split": "train"},
            {"variation_group_id": "vg_2", "lineage_key": "source", "command_text": "b", "split": "test"},
        ])
        self.assertFalse(report["passes_hard_leakage_gate"])


if __name__ == "__main__":
    unittest.main()
