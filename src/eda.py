"""Reproducible exploratory analysis for the processed nuclei dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.nuclei_data import DEFAULT_ROOT, NucleiDataset, SPLITS, load_instance_label

DEFAULT_OUTPUT = Path("outputs")
SAMPLE_SEED = 42
N_SAMPLES = 6
HISTOGRAM_BINS = 50


def select_sample_indices(length: int, count: int = N_SAMPLES, seed: int = SAMPLE_SEED) -> list[int]:
    """Select reproducible, non-adjacent examples from across the dataset."""
    if count > length:
        raise ValueError(f"Cannot select {count} samples from a dataset of length {length}")
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(length, size=count, replace=False).tolist())


def collect_training_arrays(dataset: NucleiDataset) -> tuple[np.ndarray, np.ndarray]:
    """Stack processed images and masks once for aggregate EDA calculations."""
    images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for sample in dataset:
        images.append(sample.image)
        masks.append(sample.mask)
    return np.stack(images), np.stack(masks)


def compute_statistics(root: Path | str = DEFAULT_ROOT) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Calculate requested statistics from processed training samples."""
    datasets = {split: NucleiDataset(root, split) for split in SPLITS}
    train = datasets["train"]
    images, masks = collect_training_arrays(train)
    foreground_fractions = masks.mean(axis=(1, 2), dtype=np.float64)

    # Instance IDs are consecutive in this dataset, so the maximum is the count.
    nuclei_counts = np.asarray(
        [int(load_instance_label(paths.label, train.size).max()) for paths in train.paths],
        dtype=np.int64,
    )

    summary: dict[str, object] = {
        "split_image_counts": {split: len(dataset) for split, dataset in datasets.items()},
        "image_shape": list(images.shape[1:]),
        "grayscale_intensity": {
            "minimum": float(images.min()),
            "maximum": float(images.max()),
            "mean": float(images.mean(dtype=np.float64)),
            "standard_deviation": float(images.std(dtype=np.float64)),
        },
        "foreground_fraction": {
            "mean": float(foreground_fractions.mean()),
            "median": float(np.median(foreground_fractions)),
            "minimum": float(foreground_fractions.min()),
            "maximum": float(foreground_fractions.max()),
        },
        "nuclei_per_image": {
            "mean": float(nuclei_counts.mean()),
            "median": float(np.median(nuclei_counts)),
            "minimum": int(nuclei_counts.min()),
            "maximum": int(nuclei_counts.max()),
        },
        "statistics_scope": "processed training split; split_image_counts covers all standard splits",
    }
    return summary, images, masks


def save_sample_grid(dataset: NucleiDataset, output_path: Path, indices: list[int]) -> None:
    """Save six processed images with their corresponding masks below."""
    figure, axes = plt.subplots(2, len(indices), figsize=(12, 4.4), constrained_layout=True)
    for column, index in enumerate(indices):
        sample = dataset[index]
        axes[0, column].imshow(sample.image, cmap="gray", vmin=0, vmax=1)
        axes[0, column].set_title(sample.sample_id, fontsize=9)
        axes[0, column].set_axis_off()
        axes[1, column].imshow(sample.mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1, column].set_axis_off()
    axes[0, 0].set_ylabel("Grayscale image", fontsize=10)
    axes[1, 0].set_ylabel("Binary mask", fontsize=10)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_intensity_histogram(images: np.ndarray, output_path: Path) -> None:
    """Save the aggregate processed training-pixel intensity distribution."""
    figure, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    axis.hist(images.ravel(), bins=HISTOGRAM_BINS, range=(0, 1), color="#355f8d", edgecolor="none")
    axis.set_xlabel("Grayscale intensity [0, 1]")
    axis.set_ylabel("Pixel count")
    axis.set_title("Training-set grayscale intensity distribution")
    axis.set_xlim(0, 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def run_eda(root: Path | str = DEFAULT_ROOT, output_dir: Path | str = DEFAULT_OUTPUT) -> dict[str, object]:
    """Run EDA, write figures and JSON, and return the calculated summary."""
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    summary, images, _ = compute_statistics(root)
    train = NucleiDataset(root, "train")
    indices = select_sample_indices(len(train))
    summary["sample_grid"] = {
        "seed": SAMPLE_SEED,
        "indices": indices,
        "sample_ids": [train[index].sample_id for index in indices],
    }

    save_sample_grid(train, figures_dir / "task1_sample_images.png", indices)
    save_intensity_histogram(images, figures_dir / "task1_intensity_histogram.png")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "eda_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 1 exploratory data analysis.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run_eda(args.root, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
