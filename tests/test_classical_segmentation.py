"""Tests for Task 2 segmentation, metrics, and measured features."""

import unittest

import numpy as np

from src.classical_segmentation import (
    REGION_PROPERTIES,
    cleanup_mask,
    create_numerical_summary,
    dice_score,
    extract_regionprops,
    iou_score,
    segment_otsu,
)
from src.nuclei_data import NucleiDataset


class ClassicalSegmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sample = NucleiDataset(split="train")[0]

    def test_otsu_output_shape_and_type(self) -> None:
        result = segment_otsu(self.sample.image)
        self.assertEqual(result.raw_mask.shape, self.sample.image.shape)
        self.assertEqual(result.cleaned_mask.shape, self.sample.image.shape)
        self.assertEqual(result.raw_mask.dtype, np.bool_)
        self.assertEqual(result.cleaned_mask.dtype, np.bool_)

    def test_cleanup_is_binary(self) -> None:
        cleaned = cleanup_mask(self.sample.image > 0.1)
        self.assertTrue(set(np.unique(cleaned)) <= {False, True})

    def test_dice(self) -> None:
        prediction = np.array([[1, 1], [0, 0]])
        target = np.array([[1, 0], [1, 0]])
        self.assertEqual(dice_score(prediction, target), 0.5)

    def test_iou(self) -> None:
        prediction = np.array([[1, 1], [0, 0]])
        target = np.array([[1, 0], [1, 0]])
        self.assertAlmostEqual(iou_score(prediction, target), 1 / 3)

    def test_regionprops_columns_and_summary(self) -> None:
        result = segment_otsu(self.sample.image)
        features = extract_regionprops(self.sample.image, result.cleaned_mask)
        self.assertEqual(tuple(features.columns), REGION_PROPERTIES)
        summary = create_numerical_summary(self.sample.sample_id, result.cleaned_mask, features)
        self.assertEqual(summary["number_of_objects"], len(features))
        self.assertGreater(summary["foreground_fraction"], 0)


if __name__ == "__main__":
    unittest.main()
