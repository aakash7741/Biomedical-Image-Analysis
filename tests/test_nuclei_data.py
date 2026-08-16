"""Focused checks for the data-loading and preprocessing boundary."""

import unittest

import numpy as np

from src.nuclei_data import DEFAULT_ROOT, NucleiDataset, validate_dataset


class NucleiDataTests(unittest.TestCase):
    def test_all_raw_pairs_remain_aligned(self) -> None:
        self.assertEqual(validate_dataset(), {"train": 80, "val": 20, "test": 12})

    def test_loaded_sample_has_requested_representation(self) -> None:
        sample = NucleiDataset(DEFAULT_ROOT, "train")[0]
        self.assertEqual(sample.image.shape, (256, 256))
        self.assertEqual(sample.mask.shape, (256, 256))
        self.assertEqual(sample.image.dtype, np.float32)
        self.assertEqual(sample.mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(sample.mask)) <= {0, 1})


if __name__ == "__main__":
    unittest.main()
