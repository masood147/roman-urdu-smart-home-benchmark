import unittest

from src.normalizer import RomanUrduNormalizer


class RomanUrduNormalizerTests(unittest.TestCase):
    def setUp(self):
        self.normalizer = RomanUrduNormalizer()

    def test_normalizes_known_spelling_variants_and_joining(self):
        result = self.normalizer.normalize("lite bnd krdo")
        self.assertEqual(result["normalized_text"], "light band kar do")
        self.assertEqual(
            [item["rule_id"] for item in result["transformations"]],
            ["join_krdo", "vowel_lite", "vowel_bnd"],
        )

    def test_leaves_canonical_command_unchanged(self):
        result = self.normalizer.normalize("light on kar do")
        self.assertEqual(result["normalized_text"], "light on kar do")
        self.assertFalse(result["normalization_applied"])
        self.assertEqual(result["transformations"], [])

    def test_preserves_english_device_names_and_technical_terms(self):
        text = "smart plug brightness 50 kar do"
        self.assertEqual(self.normalizer.normalize(text)["normalized_text"], text)

    def test_preserves_numeric_digits_and_normalizes_documented_words(self):
        self.assertEqual(
            self.normalizer.normalize("light brightness 70 kar do")["normalized_text"],
            "light brightness 70 kar do",
        )
        self.assertEqual(
            self.normalizer.normalize("fan speed three kro")["normalized_text"],
            "fan speed 3 karo",
        )
        self.assertEqual(
            self.normalizer.normalize("light brightness minus one krdo")["normalized_text"],
            "light brightness -1 kar do",
        )

    def test_ambiguous_command_remains_underspecified(self):
        result = self.normalizer.normalize("lite adjust krdo")
        self.assertEqual(result["normalized_text"], "light adjust kar do")
        self.assertNotIn("on", result["normalized_text"].split())
        self.assertNotIn("off", result["normalized_text"].split())

    def test_does_not_map_subjective_parameter_words(self):
        for word in ("full", "max", "tez"):
            text = f"light brightness {word} kar do"
            self.assertEqual(self.normalizer.normalize(text)["normalized_text"], text)

    def test_does_not_apply_rules_inside_larger_words(self):
        text = "someone lightweight bandh"
        self.assertEqual(self.normalizer.normalize(text)["normalized_text"], text)

    def test_does_not_guess_unapproved_compound_number_composition(self):
        text = "light brightness two three kar do"
        result = self.normalizer.normalize(text)
        self.assertEqual(result["normalized_text"], text)

    def test_non_string_input_is_safe_and_deterministic(self):
        first = self.normalizer.normalize(None)
        second = self.normalizer.normalize(None)
        self.assertEqual(first, second)
        self.assertEqual(first["normalized_text"], "")


if __name__ == "__main__":
    unittest.main()
