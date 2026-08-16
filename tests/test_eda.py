"""Tests for deterministic Task 1 EDA calculations."""

import unittest

from src.eda import compute_statistics, select_sample_indices


class EdaTests(unittest.TestCase):
    def test_sample_selection_is_deterministic_and_spread_out(self) -> None:
        indices = select_sample_indices(80)
        self.assertEqual(indices, select_sample_indices(80))
        self.assertEqual(len(indices), 6)
        self.assertEqual(len(set(indices)), 6)
        self.assertGreater(max(indices) - min(indices), 40)

    def test_statistics_use_processed_training_data(self) -> None:
        summary, images, masks = compute_statistics()
        self.assertEqual(summary["split_image_counts"], {"train": 80, "val": 20, "test": 12})
        self.assertEqual(summary["image_shape"], [256, 256])
        self.assertEqual(images.shape, (80, 256, 256))
        self.assertEqual(masks.shape, images.shape)
        self.assertGreaterEqual(summary["grayscale_intensity"]["minimum"], 0.0)
        self.assertLessEqual(summary["grayscale_intensity"]["maximum"], 1.0)
        self.assertGreaterEqual(summary["foreground_fraction"]["minimum"], 0.0)
        self.assertLessEqual(summary["foreground_fraction"]["maximum"], 1.0)


if __name__ == "__main__":
    unittest.main()
