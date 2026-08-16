"""Offline Task 4 tests; no live Ollama calls are made."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.classical_segmentation import extract_regionprops
from src.hybrid_pipeline import (
    CHECKPOINT,
    HybridValidation,
    aggregate_valid_records,
    create_audit_record,
    load_checkpoint,
    predict_mask,
    task4_numeric_summary,
    validate_hybrid_response,
)
from src.nuclei_data import NucleiDataset


class HybridPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sample = NucleiDataset(split="test")[0]
        cls.model = load_checkpoint(CHECKPOINT, "cpu")
        cls.prediction = predict_mask(cls.model, cls.sample.image, "cpu")
        cls.features = extract_regionprops(cls.sample.image, cls.prediction)
        cls.summary = task4_numeric_summary(cls.sample.sample_id, cls.prediction, cls.features)

    def test_checkpoint_loading(self) -> None:
        self.assertFalse(self.model.training)
        self.assertTrue(Path(CHECKPOINT).is_file())

    def test_predicted_mask_dimensions_and_values(self) -> None:
        self.assertEqual(self.prediction.shape, (256, 256))
        self.assertEqual(self.prediction.dtype, np.bool_)
        self.assertTrue(set(np.unique(self.prediction)) <= {False, True})

    def test_regionprops_summary(self) -> None:
        self.assertEqual(self.summary["n_objects"], len(self.features))
        self.assertGreater(self.summary["foreground_fraction"], 0)

    def test_task4_json_validation(self) -> None:
        raw = (
            f'{{"image_id":"{self.summary["image_id"]}","n_objects":{self.summary["n_objects"]},'
            f'"mean_area":{self.summary["mean_area"]},"density_class":"medium","quality_flag":"acceptable"}}\n'
            "The measurements provide a usable numerical summary."
        )
        result = validate_hybrid_response(raw, self.summary)
        self.assertTrue(result.validation_passed)

    def test_aggregation(self) -> None:
        record = {"image_id": "test_000", "n_objects": 1, "mean_area": 10.0, "density_class": "low", "quality_flag": "acceptable"}
        valid = HybridValidation(True, True, True, True, True, True, True, [], record, "Narrative")
        invalid = HybridValidation(False, False, False, False, False, False, False, ["invalid"], None, "")
        frame = aggregate_valid_records([valid, invalid])
        self.assertEqual(frame.shape, (1, 5))
        self.assertEqual(frame.iloc[0].image_id, "test_000")

    def test_audit_record_creation(self) -> None:
        validation = HybridValidation(True, True, True, True, True, True, True, [], {}, "Narrative")
        audit = create_audit_record(
            self.sample.sample_id,
            {"dice": 0.9, "iou": 0.8},
            self.summary,
            validation,
            Path("outputs/task4/predicted_masks/test_000_mask.png"),
        )
        self.assertEqual(audit["image_id"], self.sample.sample_id)
        self.assertEqual(audit["probability_threshold"], 0.5)
        self.assertIn("numerical_feature_summary", audit)


if __name__ == "__main__":
    unittest.main()
