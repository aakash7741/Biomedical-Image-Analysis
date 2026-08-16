"""Data discovery, loading, preprocessing, and validation for nuclei images."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from PIL import Image

DEFAULT_ROOT = Path("data/raw/nuclei_dataset")
DEFAULT_SIZE = (256, 256)  # Pillow uses (width, height).
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SamplePaths:
    """Paths belonging to one spatially aligned sample."""

    sample_id: str
    image: Path
    mask: Path
    label: Path


@dataclass(frozen=True)
class NucleiSample:
    """A preprocessed grayscale image and its binary segmentation mask."""

    sample_id: str
    image: np.ndarray
    mask: np.ndarray


def discover_pairs(root: Path | str, split: str) -> list[SamplePaths]:
    """Match image, binary-mask, and instance-label files by filename stem."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

    split_dir = Path(root) / split
    groups = {
        name: {path.stem: path for path in (split_dir / name).glob("*.png")}
        for name in ("images", "masks", "labels")
    }
    stem_sets = {name: set(paths) for name, paths in groups.items()}
    if not stem_sets["images"]:
        raise ValueError(f"No PNG images found in {split_dir / 'images'}")
    if len({frozenset(stems) for stems in stem_sets.values()}) != 1:
        details = ", ".join(f"{name}={len(stems)}" for name, stems in stem_sets.items())
        raise ValueError(f"Unpaired files in {split!r}: {details}")

    return [
        SamplePaths(stem, groups["images"][stem], groups["masks"][stem], groups["labels"][stem])
        for stem in sorted(stem_sets["images"])
    ]


def preprocess_pair(
    image_path: Path | str,
    mask_path: Path | str,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one pair, convert the image to grayscale, and resize both arrays."""
    with Image.open(image_path) as image_file, Image.open(mask_path) as mask_file:
        if image_file.size != mask_file.size:
            raise ValueError(
                f"Raw dimensions differ for {image_path} and {mask_path}: "
                f"{image_file.size} != {mask_file.size}"
            )

        # Nearest-neighbour interpolation cannot invent intermediate mask classes.
        mask = mask_file.convert("L").resize(size, Image.Resampling.NEAREST)

    image_array = preprocess_image(image_path, size)
    mask_array = np.asarray(mask, dtype=np.uint8)
    values = set(np.unique(mask_array).tolist())
    if not values <= {0, 255}:
        raise ValueError(f"Mask {mask_path} is not binary; found values {sorted(values)}")

    # Return class indices (0=background, 1=nucleus) for segmentation code.
    return image_array, (mask_array == 255).astype(np.uint8)


def preprocess_image(
    image_path: Path | str,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> np.ndarray:
    """Load one image with the same grayscale and bilinear preprocessing path."""
    with Image.open(image_path) as image_file:
        image = image_file.convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def load_instance_label(
    label_path: Path | str,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> np.ndarray:
    """Load a 16-bit instance-label image using class-preserving interpolation."""
    with Image.open(label_path) as label_file:
        label = label_file.resize(size, Image.Resampling.NEAREST)
        return np.asarray(label, dtype=np.uint16)


class NucleiDataset(Sequence[NucleiSample]):
    """Small framework-independent sequence that preprocesses samples on demand."""

    def __init__(
        self,
        root: Path | str = DEFAULT_ROOT,
        split: str = "train",
        size: tuple[int, int] = DEFAULT_SIZE,
    ) -> None:
        if len(size) != 2 or any(value <= 0 for value in size):
            raise ValueError(f"size must contain two positive integers, got {size}")
        self.paths = discover_pairs(root, split)
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> NucleiSample:
        paths = self.paths[index]
        image, mask = preprocess_pair(paths.image, paths.mask, self.size)
        return NucleiSample(paths.sample_id, image, mask)

    def __iter__(self) -> Iterator[NucleiSample]:
        for index in range(len(self)):
            yield self[index]


def validate_dataset(root: Path | str = DEFAULT_ROOT, size: tuple[int, int] = DEFAULT_SIZE) -> dict[str, int]:
    """Check pair naming, raw alignment, mask conventions, and processed shapes."""
    root = Path(root)
    counts: dict[str, int] = {}

    for split in SPLITS:
        paths = discover_pairs(root, split)
        for item in paths:
            with Image.open(item.image) as image_file, Image.open(item.mask) as mask_file, Image.open(item.label) as label_file:
                if not (image_file.size == mask_file.size == label_file.size):
                    raise ValueError(f"Raw image/mask/label dimensions differ for {item.sample_id}")
                raw_mask = np.asarray(mask_file.convert("L"), dtype=np.uint8)
                raw_label = np.asarray(label_file, dtype=np.uint16)

            # The binary mask must cover exactly the labelled nucleus pixels.
            if not np.array_equal(raw_mask == 255, raw_label > 0):
                raise ValueError(f"Mask and instance-label support differ for {item.sample_id}")

            image, mask = preprocess_pair(item.image, item.mask, size)
            expected_shape = (size[1], size[0])
            if image.shape != expected_shape or mask.shape != expected_shape:
                raise ValueError(f"Processed image/mask shapes differ for {item.sample_id}")
            if image.dtype != np.float32 or mask.dtype != np.uint8:
                raise TypeError(f"Unexpected processed dtypes for {item.sample_id}")
            # In this fluorescence dataset, nuclei should remain brighter than background.
            if not (image[mask == 1].mean() > image[mask == 0].mean()):
                raise ValueError(f"Image and mask appear spatially misaligned for {item.sample_id}")

        counts[split] = len(paths)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate nuclei image/mask preprocessing.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    counts = validate_dataset(args.root)
    print("Validation passed: " + ", ".join(f"{split}={count}" for split, count in counts.items()))


if __name__ == "__main__":
    main()
