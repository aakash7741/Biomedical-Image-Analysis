"""Lightweight Task 3 tests that do not train the network."""

import unittest

import torch
from torch import nn

from src.nuclei_data import DEFAULT_ROOT
from src.train_unet import BCEDiceLoss, DiceLoss, TorchNucleiDataset, dice_metric, iou_metric, threshold_predictions
from src.unet import SmallUNet


class UnetTests(unittest.TestCase):
    def test_model_shape_and_raw_logits(self) -> None:
        model = SmallUNet()
        inputs = torch.rand(1, 1, 256, 256)
        outputs = model(inputs)
        self.assertEqual(outputs.shape, inputs.shape)
        self.assertTrue(torch.is_floating_point(outputs))

    def test_dataset_tensor_shape_and_type(self) -> None:
        image, mask, image_id = TorchNucleiDataset(DEFAULT_ROOT, "train")[0]
        self.assertEqual(image.shape, (1, 256, 256))
        self.assertEqual(mask.shape, (1, 256, 256))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(mask.dtype, torch.float32)
        self.assertTrue(image_id.startswith("train_"))
        self.assertTrue(set(torch.unique(mask).tolist()) <= {0.0, 1.0})

    def test_dice_loss_perfect_prediction(self) -> None:
        logits = torch.tensor([[[[20.0, -20.0]]]])
        target = torch.tensor([[[[1.0, 0.0]]]])
        self.assertLess(float(DiceLoss()(logits, target)), 1e-6)

    def test_metrics(self) -> None:
        prediction = torch.tensor([[[[1, 1], [0, 0]]]], dtype=torch.bool)
        target = torch.tensor([[[[1, 0], [1, 0]]]], dtype=torch.bool)
        self.assertEqual(float(dice_metric(prediction, target)), 0.5)
        self.assertAlmostEqual(float(iou_metric(prediction, target)), 1 / 3)

    def test_binary_threshold(self) -> None:
        logits = torch.tensor([[-0.01, 0.0, 0.01]])
        prediction = threshold_predictions(logits)
        self.assertEqual(prediction.tolist(), [[False, True, True]])

    def test_bce_dice_is_equal_weight_combination(self) -> None:
        logits = torch.tensor([[[[0.2, -0.4]]]])
        target = torch.tensor([[[[1.0, 0.0]]]])
        expected = 0.5 * nn.BCEWithLogitsLoss()(logits, target) + 0.5 * DiceLoss()(logits, target)
        self.assertAlmostEqual(float(BCEDiceLoss()(logits, target)), float(expected), places=7)


if __name__ == "__main__":
    unittest.main()
