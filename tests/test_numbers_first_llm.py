"""Offline tests for Task 2 numbers-first output validation."""

import unittest

from src.numbers_first_llm import validate_numbers_first_response


class NumbersFirstLlmTests(unittest.TestCase):
    def test_valid_narrative_and_json(self) -> None:
        raw = (
            "The supplied measurements indicate a medium numerical density.\n"
            '{"n_objects":27,"density_class":"medium","shape_regularity":"mixed",'
            '"quality_flag":"acceptable"}'
        )
        result = validate_numbers_first_response(raw, 27)
        self.assertTrue(result.valid)
        self.assertEqual(result.parsed_json["n_objects"], 27)
        self.assertTrue(result.narrative.startswith("The supplied"))

    def test_wrong_object_count_fails_without_rewriting(self) -> None:
        raw = (
            '{"n_objects":99,"density_class":"low","shape_regularity":"regular",'
            '"quality_flag":"acceptable"}'
        )
        result = validate_numbers_first_response(raw, 27)
        self.assertFalse(result.valid)
        self.assertEqual(result.parsed_json["n_objects"], 99)


if __name__ == "__main__":
    unittest.main()
