"""Offline tests for representative selection and VLM response handling."""

import unittest

from src.vlm_description import compare_responses, rank_representative_images, validate_optimised_response


VALID_RESPONSE = (
    '{"modality":"fluorescence microscopy","tissue_type":"uncertain",'
    '"notable_features":["bright objects"],"image_quality":"clear"}'
)


class VlmDescriptionTests(unittest.TestCase):
    def test_representative_selection_is_ranked_and_deterministic(self) -> None:
        first = rank_representative_images()[0]
        second = rank_representative_images()[0]
        self.assertEqual(first, second)
        self.assertEqual(first.image_id, "train_051")
        self.assertEqual(first.nucleus_count, 30)
        self.assertEqual(first.foreground_fraction, 0.07861328125)
        self.assertEqual(first.median_nucleus_count, 30.0)
        self.assertEqual(first.median_foreground_fraction, 0.0792694091796875)
        self.assertGreaterEqual(first.selection_score, 0.0)

    def test_schema_validation_accepts_exact_schema(self) -> None:
        result = validate_optimised_response(VALID_RESPONSE)
        self.assertTrue(result.valid)
        self.assertEqual(result.errors, [])

    def test_schema_validation_preserves_failures(self) -> None:
        result = validate_optimised_response('{"modality": 4, "extra": true}')
        self.assertFalse(result.valid)
        self.assertIn("extra fields: extra", result.errors)
        self.assertIn("modality must be a string", result.errors)

    def test_response_comparison_reports_changed_fields(self) -> None:
        changed = VALID_RESPONSE.replace('"clear"', '"low contrast"')
        comparison = compare_responses([VALID_RESPONSE, VALID_RESPONSE, changed])
        self.assertFalse(comparison["raw_responses_textually_identical"])
        self.assertFalse(comparison["parsed_json_objects_identical"])
        self.assertEqual(comparison["fields_differing_across_runs"], ["image_quality"])
        self.assertTrue(comparison["all_runs_passed_schema_validation"])


if __name__ == "__main__":
    unittest.main()
