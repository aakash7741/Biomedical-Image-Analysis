"""Task 2 Otsu segmentation, validation, and region-feature extraction."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops_table
from skimage.morphology import remove_small_holes, remove_small_objects

from src.nuclei_data import DEFAULT_ROOT, NucleiDataset, SPLITS

MIN_OBJECT_SIZE = 16
MAX_HOLE_SIZE = 16
CONNECTIVITY = 2  # 8-connected foreground in two dimensions.
REPRESENTATIVE_IMAGE_ID = "train_051"
DEFAULT_OUTPUT = Path("outputs/task2")
DEFAULT_FIGURES = Path("outputs/figures")
REGION_PROPERTIES = (
    "label",
    "area",
    "perimeter",
    "eccentricity",
    "solidity",
    "extent",
    "mean_intensity",
    "major_axis_length",
    "minor_axis_length",
    "equivalent_diameter_area",
)


@dataclass(frozen=True)
class SegmentationResult:
    threshold: float
    raw_mask: np.ndarray
    cleaned_mask: np.ndarray


def cleanup_mask(mask: np.ndarray) -> np.ndarray:
    """Apply the frozen conservative training-selected 16/16 cleanup."""
    binary = np.asarray(mask, dtype=bool)
    # Current scikit-image removes components/holes up to max_size inclusively.
    cleaned = remove_small_objects(binary, max_size=MIN_OBJECT_SIZE - 1, connectivity=CONNECTIVITY)
    cleaned = remove_small_holes(cleaned, max_size=MAX_HOLE_SIZE, connectivity=CONNECTIVITY)
    return np.asarray(cleaned, dtype=bool)


def segment_otsu(image: np.ndarray) -> SegmentationResult:
    """Threshold a processed grayscale image without using its ground truth."""
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}")
    threshold = float(threshold_otsu(image))
    raw = image > threshold
    return SegmentationResult(threshold, raw, cleanup_mask(raw))


def dice_score(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes differ")
    denominator = int(prediction.sum() + target.sum())
    return 1.0 if denominator == 0 else float(2 * np.logical_and(prediction, target).sum() / denominator)


def iou_score(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes differ")
    union = int(np.logical_or(prediction, target).sum())
    return 1.0 if union == 0 else float(np.logical_and(prediction, target).sum() / union)


def extract_regionprops(image: np.ndarray, cleaned_mask: np.ndarray) -> pd.DataFrame:
    """Return one row per 8-connected predicted component."""
    labelled = label(cleaned_mask, connectivity=CONNECTIVITY)
    table = regionprops_table(labelled, intensity_image=image, properties=REGION_PROPERTIES)
    return pd.DataFrame(table, columns=REGION_PROPERTIES)


def create_numerical_summary(image_id: str, mask: np.ndarray, features: pd.DataFrame) -> dict[str, object]:
    """Create a numbers-only summary from a predicted mask and feature table."""
    areas = features["area"].to_numpy(dtype=float)
    minor = features["minor_axis_length"].to_numpy(dtype=float)
    major = features["major_axis_length"].to_numpy(dtype=float)
    ratios = np.divide(major, minor, out=np.full_like(major, np.nan), where=minor > 0)

    def mean(column: str) -> float | None:
        return None if features.empty else float(features[column].mean())

    return {
        "image_id": image_id,
        "number_of_objects": int(len(features)),
        "foreground_fraction": float(np.asarray(mask, dtype=bool).mean()),
        "mean_object_area_pixels": None if not len(areas) else float(areas.mean()),
        "median_object_area_pixels": None if not len(areas) else float(np.median(areas)),
        "object_area_standard_deviation_pixels": None if not len(areas) else float(areas.std()),
        "mean_eccentricity": mean("eccentricity"),
        "mean_solidity": mean("solidity"),
        "mean_extent": mean("extent"),
        "mean_object_intensity": mean("mean_intensity"),
        "mean_major_minor_axis_ratio": None if not np.isfinite(ratios).any() else float(np.nanmean(ratios)),
    }


def format_numerical_summary(summary: dict[str, object]) -> str:
    """Format only measured values for the text-model prompt."""
    def value(key: str, digits: int = 6) -> str:
        item = summary[key]
        return "unavailable" if item is None else f"{float(item):.{digits}f}"

    return "\n".join(
        [
            f"Number of objects: {summary['number_of_objects']}",
            f"Foreground fraction: {value('foreground_fraction')}",
            f"Mean object area: {value('mean_object_area_pixels')} pixels",
            f"Median object area: {value('median_object_area_pixels')} pixels",
            f"Area standard deviation: {value('object_area_standard_deviation_pixels')} pixels",
            f"Mean eccentricity: {value('mean_eccentricity')}",
            f"Mean solidity: {value('mean_solidity')}",
            f"Mean extent: {value('mean_extent')}",
            f"Mean object intensity: {value('mean_object_intensity')}",
            f"Mean major/minor axis ratio: {value('mean_major_minor_axis_ratio')}",
        ]
    )


def evaluate_validation(root: Path | str = DEFAULT_ROOT) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for sample in NucleiDataset(root, "val"):
        result = segment_otsu(sample.image)
        rows.append(
            {
                "image_id": sample.sample_id,
                "otsu_threshold": result.threshold,
                "raw_dice": dice_score(result.raw_mask, sample.mask),
                "raw_iou": iou_score(result.raw_mask, sample.mask),
                "cleaned_dice": dice_score(result.cleaned_mask, sample.mask),
                "cleaned_iou": iou_score(result.cleaned_mask, sample.mask),
                "predicted_foreground_fraction": float(result.cleaned_mask.mean()),
                "ground_truth_foreground_fraction": float(sample.mask.mean()),
            }
        )
    return pd.DataFrame(rows)


def metric_summary(metrics: pd.DataFrame) -> dict[str, object]:
    return {
        "cleanup": {
            "minimum_object_size_pixels": MIN_OBJECT_SIZE,
            "maximum_hole_size_pixels": MAX_HOLE_SIZE,
            "connectivity": CONNECTIVITY,
            "selection_split": "train",
            "selection_mean_training_dice": 0.979785204147614,
            "selection_note": "16/16 was the most conservative tied optimum among 16/24/32 pixel candidates",
        },
        "validation": {
            "n_images": int(len(metrics)),
            "raw": {
                "mean_dice": float(metrics["raw_dice"].mean()),
                "median_dice": float(metrics["raw_dice"].median()),
                "mean_iou": float(metrics["raw_iou"].mean()),
                "median_iou": float(metrics["raw_iou"].median()),
            },
            "cleaned": {
                "mean_dice": float(metrics["cleaned_dice"].mean()),
                "median_dice": float(metrics["cleaned_dice"].median()),
                "mean_iou": float(metrics["cleaned_iou"].mean()),
                "median_iou": float(metrics["cleaned_iou"].median()),
            },
        },
    }


def select_validation_examples(metrics: pd.DataFrame) -> list[str]:
    """Choose lowest, nearest-to-median, and highest cleaned-Dice cases."""
    ordered = metrics.sort_values(["cleaned_dice", "image_id"]).reset_index(drop=True)
    median_value = float(metrics["cleaned_dice"].median())
    middle = metrics.assign(distance=(metrics["cleaned_dice"] - median_value).abs()).sort_values(
        ["distance", "image_id"]
    ).iloc[0]
    return [str(ordered.iloc[0]["image_id"]), str(middle["image_id"]), str(ordered.iloc[-1]["image_id"])]


def save_validation_figure(root: Path | str, metrics: pd.DataFrame, output_path: Path) -> None:
    dataset = NucleiDataset(root, "val")
    by_id = {sample.sample_id: sample for sample in dataset}
    selected = select_validation_examples(metrics)
    figure, axes = plt.subplots(3, 4, figsize=(10, 7.5), constrained_layout=True)
    column_titles = ("Grayscale", "Raw Otsu", "Cleaned Otsu", "Ground truth")
    quality = ("Lowest cleaned Dice", "Median cleaned Dice", "Highest cleaned Dice")
    for row, image_id in enumerate(selected):
        sample = by_id[image_id]
        result = segment_otsu(sample.image)
        images = (sample.image, result.raw_mask, result.cleaned_mask, sample.mask)
        for column, displayed in enumerate(images):
            axes[row, column].imshow(displayed, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row, column].set_axis_off()
            if row == 0:
                axes[row, column].set_title(column_titles[column])
        score = float(metrics.loc[metrics["image_id"] == image_id, "cleaned_dice"].iloc[0])
        axes[row, 0].text(
            -0.06,
            0.5,
            f"{quality[row]}\n{image_id}\nDice={score:.4f}",
            transform=axes[row, 0].transAxes,
            ha="right",
            va="center",
            fontsize=9,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def analyse_all_images(root: Path | str) -> tuple[pd.DataFrame, dict[str, tuple[pd.DataFrame, dict[str, object]]]]:
    summaries: list[dict[str, object]] = []
    details: dict[str, tuple[pd.DataFrame, dict[str, object]]] = {}
    for split in SPLITS:
        for sample in NucleiDataset(root, split):
            result = segment_otsu(sample.image)
            features = extract_regionprops(sample.image, result.cleaned_mask)
            summary = create_numerical_summary(sample.sample_id, result.cleaned_mask, features)
            summaries.append({"split": split, **summary})
            details[sample.sample_id] = (features, summary)
    return pd.DataFrame(summaries), details


def run_task2_segmentation(
    root: Path | str = DEFAULT_ROOT,
    output_dir: Path | str = DEFAULT_OUTPUT,
    figures_dir: Path | str = DEFAULT_FIGURES,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_validation(root)
    metrics.to_csv(output_dir / "otsu_validation_metrics.csv", index=False)
    metrics_summary = metric_summary(metrics)
    (output_dir / "otsu_validation_summary.json").write_text(
        json.dumps(metrics_summary, indent=2) + "\n", encoding="utf-8"
    )
    save_validation_figure(root, metrics, Path(figures_dir) / "task2_otsu_examples.png")

    per_image, details = analyse_all_images(root)
    per_image.to_csv(output_dir / "per_image_feature_summaries.csv", index=False)
    features, representative = details[REPRESENTATIVE_IMAGE_ID]
    features.to_csv(output_dir / "representative_regionprops.csv", index=False)
    (output_dir / "representative_numerical_summary.json").write_text(
        json.dumps(representative, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "representative_numerical_summary.txt").write_text(
        format_numerical_summary(representative) + "\n", encoding="utf-8"
    )
    result = {"metrics": metrics_summary, "representative_summary": representative}
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 2 classical segmentation and feature extraction.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()
    run_task2_segmentation(args.root, args.output_dir, args.figures_dir)


if __name__ == "__main__":
    main()
