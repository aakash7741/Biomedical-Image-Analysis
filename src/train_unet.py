"""Train and evaluate three small U-Net loss variants for Task 3."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.classical_segmentation import cleanup_mask, segment_otsu
from src.nuclei_data import DEFAULT_ROOT, NucleiDataset
from src.unet import SmallUNet

SEED = 42
EPOCHS = 30
BATCH_SIZE = 4
LEARNING_RATE = 1e-3
THRESHOLD = 0.5
OUTPUT_DIR = Path("outputs/task3")
FIGURES_DIR = Path("outputs/figures")
MODELS_DIR = Path("models")
OTSU_METRICS_PATH = Path("outputs/task2/otsu_validation_metrics.csv")
LOSS_NAMES = ("bce", "dice", "bce_dice")


class TorchNucleiDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Tensor adapter around the existing processed-data loader."""

    def __init__(self, root: Path | str, split: str, augment: bool = False) -> None:
        if augment and split != "train":
            raise ValueError("Augmentation is permitted only for the training split")
        self.dataset = NucleiDataset(root, split)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.dataset[index]
        image = torch.from_numpy(sample.image.copy()).unsqueeze(0).float()
        mask = torch.from_numpy(sample.mask.copy()).unsqueeze(0).float()
        if self.augment:
            if torch.rand(()) < 0.5:
                image, mask = torch.flip(image, (-1,)), torch.flip(mask, (-1,))
            if torch.rand(()) < 0.5:
                image, mask = torch.flip(image, (-2,)), torch.flip(mask, (-2,))
            rotations = int(torch.randint(0, 4, ()).item())
            image, mask = torch.rot90(image, rotations, (-2, -1)), torch.rot90(mask, rotations, (-2, -1))
        return image.contiguous(), mask.contiguous(), sample.sample_id


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probabilities = torch.sigmoid(logits)
        dimensions = tuple(range(1, probabilities.ndim))
        intersection = (probabilities * targets).sum(dim=dimensions)
        denominator = probabilities.sum(dim=dimensions) + targets.sum(dim=dimensions)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.bce(logits, targets) + 0.5 * self.dice(logits, targets)


def make_loss(name: str) -> nn.Module:
    losses: dict[str, Callable[[], nn.Module]] = {
        "bce": nn.BCEWithLogitsLoss,
        "dice": DiceLoss,
        "bce_dice": BCEDiceLoss,
    }
    if name not in losses:
        raise ValueError(f"Unknown loss {name!r}")
    return losses[name]()


def threshold_predictions(logits: torch.Tensor, threshold: float = THRESHOLD) -> torch.Tensor:
    return torch.sigmoid(logits) >= threshold


def dice_metric(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction, target = prediction.bool(), target.bool()
    dimensions = tuple(range(1, prediction.ndim))
    intersection = (prediction & target).sum(dim=dimensions).float()
    denominator = prediction.sum(dim=dimensions).float() + target.sum(dim=dimensions).float()
    return torch.where(denominator == 0, torch.ones_like(denominator), 2 * intersection / denominator)


def iou_metric(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction, target = prediction.bool(), target.bool()
    dimensions = tuple(range(1, prediction.ndim))
    intersection = (prediction & target).sum(dim=dimensions).float()
    union = (prediction | target).sum(dim=dimensions).float()
    return torch.where(union == 0, torch.ones_like(union), intersection / union)


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_loaders(root: Path | str) -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(SEED)
    train = TorchNucleiDataset(root, "train", augment=True)
    validation = TorchNucleiDataset(root, "val", augment=False)
    return (
        DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=generator),
        DataLoader(validation, batch_size=BATCH_SIZE, shuffle=False, num_workers=0),
    )


def train_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    for images, masks, _ in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), masks)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    rows: list[dict[str, object]] = []
    criterion_losses: list[float] = []
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for images, masks, image_ids in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        predictions = threshold_predictions(logits)
        criterion_losses.extend([float(loss_fn(logits[i : i + 1], masks[i : i + 1]).item()) for i in range(len(images))])
        bce_losses = bce(logits, masks).mean(dim=(1, 2, 3))
        dices = dice_metric(predictions, masks)
        ious = iou_metric(predictions, masks)
        for index, image_id in enumerate(image_ids):
            rows.append(
                {
                    "image_id": image_id,
                    "validation_bce_loss": float(bce_losses[index].item()),
                    "dice": float(dices[index].item()),
                    "iou": float(ious[index].item()),
                    "predicted_foreground_fraction": float(predictions[index].float().mean().item()),
                    "ground_truth_foreground_fraction": float(masks[index].mean().item()),
                }
            )
    frame = pd.DataFrame(rows)
    aggregates = {
        "validation_loss": float(np.mean(criterion_losses)),
        "mean_dice": float(frame["dice"].mean()),
        "median_dice": float(frame["dice"].median()),
        "mean_iou": float(frame["iou"].mean()),
        "median_iou": float(frame["iou"].median()),
    }
    return aggregates, frame


@dataclass(frozen=True)
class VariantResult:
    loss_name: str
    best_epoch: int
    best_validation_dice: float
    mean_validation_dice: float
    median_validation_dice: float
    mean_validation_iou: float
    median_validation_iou: float
    parameter_count: int
    checkpoint: str


def train_variant(name: str, root: Path | str, device: torch.device, output_dir: Path, models_dir: Path) -> tuple[VariantResult, pd.DataFrame, pd.DataFrame]:
    set_seeds(SEED)
    train_loader, validation_loader = make_loaders(root)
    model = SmallUNet().to(device)
    loss_fn = make_loss(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    checkpoint = models_dir / f"unet_{name}_best.pt"
    best_dice, best_epoch = -1.0, 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, EPOCHS + 1):
        training_loss = train_epoch(model, train_loader, loss_fn, optimizer, device)
        aggregates, _ = evaluate(model, validation_loader, loss_fn, device)
        history.append(
            {
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_loss": aggregates["validation_loss"],
                "validation_dice": aggregates["mean_dice"],
                "validation_iou": aggregates["mean_iou"],
            }
        )
        print(
            f"{name:8s} epoch {epoch:02d}/{EPOCHS}: train_loss={training_loss:.6f} "
            f"val_loss={aggregates['validation_loss']:.6f} val_dice={aggregates['mean_dice']:.6f} "
            f"val_iou={aggregates['mean_iou']:.6f}",
            flush=True,
        )
        if aggregates["mean_dice"] > best_dice:
            best_dice, best_epoch = aggregates["mean_dice"], epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "loss_name": name,
                    "best_epoch": best_epoch,
                    "best_validation_dice": best_dice,
                    "settings": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "seed": SEED, "threshold": THRESHOLD},
                },
                checkpoint,
            )

    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    aggregates, per_image = evaluate(model, validation_loader, loss_fn, device)
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output_dir / f"history_{name}.csv", index=False)
    per_image.to_csv(output_dir / f"validation_metrics_{name}.csv", index=False)
    result = VariantResult(
        loss_name=name,
        best_epoch=best_epoch,
        best_validation_dice=best_dice,
        mean_validation_dice=aggregates["mean_dice"],
        median_validation_dice=aggregates["median_dice"],
        mean_validation_iou=aggregates["mean_iou"],
        median_validation_iou=aggregates["median_iou"],
        parameter_count=parameter_count,
        checkpoint=str(checkpoint),
    )
    return result, history_frame, per_image


def save_curves(histories: dict[str, pd.DataFrame], figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for name, history in histories.items():
        axes[0].plot(history["epoch"], history["training_loss"], label=name)
        axes[1].plot(history["epoch"], history["validation_loss"], label=name)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Validation loss", xlabel="Epoch", ylabel="Loss")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.25)
    figure.savefig(figures_dir / "task3_loss_curves.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for name, history in histories.items():
        axis.plot(history["epoch"], history["validation_dice"], label=name)
    axis.set(title="Validation Dice by loss", xlabel="Epoch", ylabel="Mean validation Dice", ylim=(0, 1))
    axis.legend()
    axis.grid(alpha=0.25)
    figure.savefig(figures_dir / "task3_dice_curves.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def compare_with_otsu(results: list[VariantResult], otsu_path: Path, output_dir: Path) -> pd.DataFrame:
    otsu = pd.read_csv(otsu_path)
    rows = [
        {"method": "raw_otsu", "mean_dice": otsu.raw_dice.mean(), "median_dice": otsu.raw_dice.median(), "mean_iou": otsu.raw_iou.mean(), "median_iou": otsu.raw_iou.median()},
        {"method": "cleaned_otsu", "mean_dice": otsu.cleaned_dice.mean(), "median_dice": otsu.cleaned_dice.median(), "mean_iou": otsu.cleaned_iou.mean(), "median_iou": otsu.cleaned_iou.median()},
    ]
    rows.extend(
        {"method": f"unet_{item.loss_name}", "mean_dice": item.mean_validation_dice, "median_dice": item.median_validation_dice, "mean_iou": item.mean_validation_iou, "median_iou": item.median_validation_iou}
        for item in results
    )
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "otsu_unet_comparison.csv", index=False)
    return frame


def select_comparison_examples(comparison: pd.DataFrame) -> list[str]:
    favourable = comparison.sort_values(["dice_difference_unet_minus_otsu", "image_id"], ascending=[False, True]).iloc[0].image_id
    otsu_favourable = comparison.sort_values(["dice_difference_unet_minus_otsu", "image_id"], ascending=[True, True]).iloc[0].image_id
    median = float(comparison.unet_dice.median())
    candidates = comparison.loc[~comparison.image_id.isin({favourable, otsu_favourable})].copy()
    # Round away insignificant CSV floating-point differences before the ID tie-break.
    candidates["distance"] = (candidates.unet_dice - median).abs().round(12)
    median_id = candidates.sort_values(["distance", "image_id"]).iloc[0].image_id
    return [str(favourable), str(otsu_favourable), str(median_id)]


@torch.no_grad()
def predict_best_model(checkpoint: Path, root: Path | str, device: torch.device) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    model = SmallUNet().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    loader = DataLoader(TorchNucleiDataset(root, "val"), batch_size=BATCH_SIZE, shuffle=False)
    rows: list[dict[str, object]] = []
    predictions: dict[str, np.ndarray] = {}
    for images, masks, image_ids in loader:
        logits = model(images.to(device))
        predicted = threshold_predictions(logits).cpu()
        for index, image_id in enumerate(image_ids):
            prediction = predicted[index, 0]
            target = masks[index, 0].bool()
            tp = int((prediction & target).sum())
            fp = int((prediction & ~target).sum())
            fn = int((~prediction & target).sum())
            tn = int((~prediction & ~target).sum())
            if fp > 1.25 * fn:
                failure = "false-positive foreground"
            elif fn > 1.25 * fp:
                failure = "missed foreground"
            else:
                failure = "boundary disagreement"
            rows.append({"image_id": image_id, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "dominant_error_type": failure})
            predictions[image_id] = prediction.numpy()
    return pd.DataFrame(rows), predictions


def save_validation_examples(root: Path | str, selected: list[str], predictions: dict[str, np.ndarray], comparison: pd.DataFrame, output_path: Path) -> None:
    dataset = NucleiDataset(root, "val")
    samples = {sample.sample_id: sample for sample in dataset}
    minimum_difference = float(comparison.dice_difference_unet_minus_otsu.min())
    second_label = "Largest Otsu advantage" if minimum_difference < 0 else "Smallest U-Net advantage\n(U-Net won all 20)"
    labels = ("Largest U-Net advantage", second_label, "Median U-Net Dice")
    figure, axes = plt.subplots(3, 4, figsize=(10, 7.5), constrained_layout=True)
    for row, image_id in enumerate(selected):
        sample = samples[image_id]
        otsu = cleanup_mask(segment_otsu(sample.image).raw_mask)
        values = (sample.image, sample.mask, predictions[image_id], otsu)
        metric = comparison.loc[comparison.image_id == image_id].iloc[0]
        for column, displayed in enumerate(values):
            axes[row, column].imshow(displayed, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row, column].set_axis_off()
        if row == 0:
            for column, title in enumerate(("Input", "Ground truth", "U-Net", "Cleaned Otsu")):
                axes[row, column].set_title(title)
        axes[row, 0].text(-0.07, 0.5, f"{labels[row]}\n{image_id}\nU-Net={metric.unet_dice:.4f}\nOtsu={metric.cleaned_otsu_dice:.4f}", transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def run_experiment(root: Path | str = DEFAULT_ROOT, output_dir: Path | str = OUTPUT_DIR, figures_dir: Path | str = FIGURES_DIR, models_dir: Path | str = MODELS_DIR) -> dict[str, object]:
    output_dir, figures_dir, models_dir = Path(output_dir), Path(figures_dir), Path(models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    results: list[VariantResult] = []
    histories: dict[str, pd.DataFrame] = {}
    per_variant: dict[str, pd.DataFrame] = {}
    for name in LOSS_NAMES:
        result, history, per_image = train_variant(name, root, device, output_dir, models_dir)
        results.append(result)
        histories[name] = history
        per_variant[name] = per_image

    comparison_table = pd.DataFrame([asdict(item) for item in results])
    comparison_table.to_csv(output_dir / "model_comparison.csv", index=False)
    save_curves(histories, figures_dir)
    otsu_unet = compare_with_otsu(results, OTSU_METRICS_PATH, output_dir)
    best = max(results, key=lambda item: item.mean_validation_dice)
    otsu = pd.read_csv(OTSU_METRICS_PATH)
    best_metrics = per_variant[best.loss_name].rename(columns={"dice": "unet_dice", "iou": "unet_iou"})
    per_image = best_metrics[["image_id", "unet_dice", "unet_iou"]].merge(
        otsu[["image_id", "cleaned_dice", "cleaned_iou"]].rename(columns={"cleaned_dice": "cleaned_otsu_dice", "cleaned_iou": "cleaned_otsu_iou"}), on="image_id"
    )
    per_image["dice_difference_unet_minus_otsu"] = per_image.unet_dice - per_image.cleaned_otsu_dice
    per_image["iou_difference_unet_minus_otsu"] = per_image.unet_iou - per_image.cleaned_otsu_iou
    per_image.to_csv(output_dir / "per_image_unet_vs_otsu.csv", index=False)
    selected = select_comparison_examples(per_image)
    errors, predictions = predict_best_model(Path(best.checkpoint), root, device)
    errors.to_csv(output_dir / "error_analysis.csv", index=False)
    save_validation_examples(root, selected, predictions, per_image, figures_dir / "task3_validation_examples.png")
    summary = {
        "device": str(device),
        "settings": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "optimizer": "Adam", "seed": SEED, "threshold": THRESHOLD},
        "models": [asdict(item) for item in results],
        "best_loss": best.loss_name,
        "selected_examples": {
            "unet_favourable": selected[0],
            "otsu_favourable": selected[1] if float(per_image.dice_difference_unet_minus_otsu.min()) < 0 else None,
            "smallest_unet_advantage": selected[1],
            "median_unet": selected[2],
            "otsu_outperformed_unet_on_any_image": bool((per_image.dice_difference_unet_minus_otsu < 0).any()),
        },
        "otsu_comparison": otsu_unet.to_dict(orient="records"),
    }
    (output_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Task 3 U-Net loss variants.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    run_experiment(args.root, args.output_dir, args.figures_dir, args.models_dir)


if __name__ == "__main__":
    main()
