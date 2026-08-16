"""Offline tests for robustness pairing and propagation calculations."""

import unittest

import numpy as np

from src.robustness import (
    calculate_image_differences,
    compare_features,
    compare_masks,
    earliest_detectable_stage,
    pair_corrupted_images,
)


class RobustnessTests(unittest.TestCase):
    def test_clean_corrupted_pairing(self) -> None:
        pairs = pair_corrupted_images()
        self.assertEqual(len(pairs), 4)
        self.assertTrue(all(pair.exact_pairing and pair.spatially_aligned for pair in pairs))
        self.assertEqual({pair.clean_id for pair in pairs}, {"test_000", "test_004"})

    def test_image_difference_calculations(self) -> None:
        clean = np.zeros((8, 8), dtype=np.float32)
        corrupted = np.ones((8, 8), dtype=np.float32)
        result = calculate_image_differences(clean, corrupted)
        self.assertEqual(result["mean_absolute_pixel_difference"], 1.0)
        self.assertEqual(result["rmse"], 1.0)

    def test_mask_comparison(self) -> None:
        clean = np.array([[1, 0], [0, 0]], dtype=bool)
        corrupted = np.array([[1, 1], [0, 0]], dtype=bool)
        result = compare_masks(clean, corrupted)
        self.assertEqual(result["predicted_mask_pixel_disagreement_fraction"], 0.25)
        self.assertAlmostEqual(result["clean_corrupted_prediction_dice"], 2 / 3)

    def test_feature_differences(self) -> None:
        clean = {field: 2.0 for field in ("n_objects", "foreground_fraction", "mean_area", "median_area", "area_standard_deviation", "mean_eccentricity", "mean_solidity", "mean_extent", "mean_object_intensity", "mean_major_minor_axis_ratio")}
        corrupted = {field: 3.0 for field in clean}
        result = compare_features(clean, corrupted)
        self.assertEqual(result["n_objects_absolute_change"], 1.0)
        self.assertEqual(result["mean_area_percentage_change"], 50.0)

    def test_earliest_propagation_stage(self) -> None:
        self.assertEqual(earliest_detectable_stage(True, True, True, True, True), "image statistics")
        self.assertEqual(earliest_detectable_stage(False, True, True, True, True), "predicted segmentation mask")


if __name__ == "__main__":
    unittest.main()
