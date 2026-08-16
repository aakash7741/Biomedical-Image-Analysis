"""Optional frozen-model robustness propagation experiment."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from src.classical_segmentation import extract_regionprops
from src.hybrid_pipeline import (
    CHECKPOINT,
    OLLAMA_MODEL,
    OLLAMA_URL,
    PROMPT_PATH,
    format_task4_summary,
    load_checkpoint,
    predict_mask,
    task4_numeric_summary,
    validate_hybrid_response,
)
from src.nuclei_data import DEFAULT_ROOT, NucleiDataset, preprocess_image
from src.numbers_first_llm import ollama_generate
from src.train_unet import dice_metric, iou_metric

CORRUPTED_DIR = DEFAULT_ROOT / "test_corrupted" / "images"
OUTPUT_DIR = Path("outputs/robustness")
FIGURE_PATH = Path("outputs/figures/robustness_propagation.png")
TASK4_DIR = Path("outputs/task4")
FEATURE_FIELDS = (
    "n_objects",
    "foreground_fraction",
    "mean_area",
    "median_area",
    "area_standard_deviation",
    "mean_eccentricity",
    "mean_solidity",
    "mean_extent",
    "mean_object_intensity",
    "mean_major_minor_axis_ratio",
)


@dataclass(frozen=True)
class CorruptedPair:
    corrupted_id: str
    corrupted_path: Path
    clean_id: str
    clean_path: Path
    clean_size: tuple[int, int]
    corrupted_size: tuple[int, int]
    exact_pairing: bool
    spatially_aligned: bool


def pair_corrupted_images(root: Path | str = DEFAULT_ROOT) -> list[CorruptedPair]:
    """Pair by a unique complete clean stem followed by an underscore suffix."""
    root = Path(root)
    clean_paths = {path.stem: path for path in (root / "test" / "images").glob("*.png")}
    pairs: list[CorruptedPair] = []
    for corrupted_path in sorted((root / "test_corrupted" / "images").glob("*.png")):
        matches = [stem for stem in clean_paths if corrupted_path.stem.startswith(stem + "_")]
        if len(matches) != 1:
            raise ValueError(f"Cannot establish a unique clean pairing for {corrupted_path.name}: {matches}")
        clean_id = matches[0]
        with Image.open(clean_paths[clean_id]) as clean_file, Image.open(corrupted_path) as corrupted_file:
            clean_size, corrupted_size = clean_file.size, corrupted_file.size
        aligned = clean_size == corrupted_size
        pairs.append(
            CorruptedPair(
                corrupted_id=corrupted_path.stem,
                corrupted_path=corrupted_path,
                clean_id=clean_id,
                clean_path=clean_paths[clean_id],
                clean_size=clean_size,
                corrupted_size=corrupted_size,
                exact_pairing=True,
                spatially_aligned=aligned,
            )
        )
    if len(pairs) != 4:
        raise ValueError(f"Expected four corrupted images, found {len(pairs)}")
    if not all(pair.spatially_aligned for pair in pairs):
        raise ValueError("At least one paired image differs in dimensions; spatial comparison is unsafe")
    return pairs


def calculate_image_differences(clean: np.ndarray, corrupted: np.ndarray) -> dict[str, float]:
    if clean.shape != corrupted.shape:
        raise ValueError("Clean and corrupted image dimensions differ")
    difference = np.asarray(corrupted, dtype=np.float64) - np.asarray(clean, dtype=np.float64)
    return {
        "clean_mean_intensity": float(clean.mean()),
        "corrupted_mean_intensity": float(corrupted.mean()),
        "clean_intensity_standard_deviation": float(clean.std()),
        "corrupted_intensity_standard_deviation": float(corrupted.std()),
        "clean_minimum_intensity": float(clean.min()),
        "corrupted_minimum_intensity": float(corrupted.min()),
        "clean_maximum_intensity": float(clean.max()),
        "corrupted_maximum_intensity": float(corrupted.max()),
        "mean_absolute_pixel_difference": float(np.abs(difference).mean()),
        "rmse": float(np.sqrt(np.square(difference).mean())),
        "ssim": float(structural_similarity(clean, corrupted, data_range=1.0)),
    }


def compare_masks(clean_mask: np.ndarray, corrupted_mask: np.ndarray) -> dict[str, float]:
    if clean_mask.shape != corrupted_mask.shape:
        raise ValueError("Clean and corrupted mask dimensions differ")
    clean_tensor = torch.from_numpy(clean_mask).unsqueeze(0).unsqueeze(0)
    corrupted_tensor = torch.from_numpy(corrupted_mask).unsqueeze(0).unsqueeze(0)
    return {
        "clean_predicted_foreground_fraction": float(clean_mask.mean()),
        "corrupted_predicted_foreground_fraction": float(corrupted_mask.mean()),
        "predicted_mask_pixel_disagreement_fraction": float(np.not_equal(clean_mask, corrupted_mask).mean()),
        "clean_corrupted_prediction_dice": float(dice_metric(clean_tensor, corrupted_tensor).item()),
    }


def compare_features(clean: dict[str, Any], corrupted: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field in FEATURE_FIELDS:
        clean_value, corrupted_value = clean[field], corrupted[field]
        result[f"clean_{field}"] = clean_value
        result[f"corrupted_{field}"] = corrupted_value
        if clean_value is None or corrupted_value is None:
            result[f"{field}_absolute_change"] = None
            result[f"{field}_percentage_change"] = None
            continue
        change = float(corrupted_value) - float(clean_value)
        result[f"{field}_absolute_change"] = change
        result[f"{field}_percentage_change"] = None if float(clean_value) == 0 else 100.0 * change / float(clean_value)
    return result


def earliest_detectable_stage(
    image_changed: bool,
    mask_changed: bool,
    features_changed: bool,
    json_changed: bool,
    narrative_changed: bool,
) -> str:
    stages = (
        (image_changed, "image statistics"),
        (mask_changed, "predicted segmentation mask"),
        (features_changed, "regionprops/numerical features"),
        (json_changed, "structured LLM JSON"),
        (narrative_changed, "narrative"),
    )
    return next((name for changed, name in stages if changed), "no measurable difference")


def save_figure(
    pairs: list[CorruptedPair],
    clean_images: dict[str, np.ndarray],
    corrupted_images: dict[str, np.ndarray],
    clean_masks: dict[str, np.ndarray],
    corrupted_masks: dict[str, np.ndarray],
    ground_truth: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(len(pairs), 5, figsize=(12, 9), constrained_layout=True)
    titles = ("Clean image", "Corrupted image", "Clean prediction", "Corrupted prediction", "Ground truth")
    for row, pair in enumerate(pairs):
        displayed = (
            clean_images[pair.corrupted_id], corrupted_images[pair.corrupted_id],
            clean_masks[pair.corrupted_id], corrupted_masks[pair.corrupted_id], ground_truth[pair.clean_id],
        )
        for column, image in enumerate(displayed):
            axes[row, column].imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row, column].add_patch(
                Rectangle((-0.5, -0.5), image.shape[1], image.shape[0], fill=False, edgecolor="0.6", linewidth=0.8)
            )
            axes[row, column].set_axis_off()
            if row == 0:
                axes[row, column].set_title(titles[column])
        axes[row, 0].text(-0.07, 0.5, f"{pair.corrupted_id}\nclean: {pair.clean_id}", transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def run_robustness(
    root: Path | str = DEFAULT_ROOT,
    output_dir: Path | str = OUTPUT_DIR,
    checkpoint: Path | str = CHECKPOINT,
    model_name: str = OLLAMA_MODEL,
    ollama_url: str = OLLAMA_URL,
) -> dict[str, Any]:
    root, output_dir = Path(root), Path(output_dir)
    mask_dir, raw_dir = output_dir / "predicted_masks", output_dir / "llm_raw"
    json_dir, narrative_dir = output_dir / "json_records", output_dir / "narratives"
    for directory in (output_dir, mask_dir, raw_dir, json_dir, narrative_dir):
        directory.mkdir(parents=True, exist_ok=True)
    pairs = pair_corrupted_images(root)
    test_dataset = NucleiDataset(root, "test")
    clean_samples = {sample.sample_id: sample for sample in test_dataset}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(checkpoint, device)

    image_rows: list[dict[str, Any]] = []
    segmentation_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    clean_images: dict[str, np.ndarray] = {}
    corrupted_images: dict[str, np.ndarray] = {}
    clean_predictions: dict[str, np.ndarray] = {}
    corrupted_predictions: dict[str, np.ndarray] = {}
    ground_truth = {image_id: sample.mask for image_id, sample in clean_samples.items()}
    clean_summaries: dict[str, dict[str, Any]] = {}
    corrupted_summaries: dict[str, dict[str, Any]] = {}

    for pair in pairs:
        clean = clean_samples[pair.clean_id].image
        corrupted = preprocess_image(pair.corrupted_path)
        clean_prediction = predict_mask(model, clean, device)
        corrupted_prediction = predict_mask(model, corrupted, device)
        clean_images[pair.corrupted_id], corrupted_images[pair.corrupted_id] = clean, corrupted
        clean_predictions[pair.corrupted_id], corrupted_predictions[pair.corrupted_id] = clean_prediction, corrupted_prediction
        Image.fromarray(corrupted_prediction.astype(np.uint8) * 255, mode="L").save(mask_dir / f"{pair.corrupted_id}_mask.png")

        image_rows.append(
            {
                "corrupted_id": pair.corrupted_id, "clean_id": pair.clean_id,
                "clean_width": pair.clean_size[0], "clean_height": pair.clean_size[1],
                "corrupted_width": pair.corrupted_size[0], "corrupted_height": pair.corrupted_size[1],
                "exact_pairing": pair.exact_pairing, "spatially_aligned": pair.spatially_aligned,
                **calculate_image_differences(clean, corrupted),
            }
        )
        mask_comparison = compare_masks(clean_prediction, corrupted_prediction)
        target = clean_samples[pair.clean_id].mask.astype(bool)
        clean_tensor = torch.from_numpy(clean_prediction).unsqueeze(0).unsqueeze(0)
        corrupted_tensor = torch.from_numpy(corrupted_prediction).unsqueeze(0).unsqueeze(0)
        target_tensor = torch.from_numpy(target).unsqueeze(0).unsqueeze(0)
        clean_dice, corrupted_dice = float(dice_metric(clean_tensor, target_tensor)), float(dice_metric(corrupted_tensor, target_tensor))
        clean_iou, corrupted_iou = float(iou_metric(clean_tensor, target_tensor)), float(iou_metric(corrupted_tensor, target_tensor))
        segmentation_rows.append(
            {
                "corrupted_id": pair.corrupted_id, "clean_id": pair.clean_id, **mask_comparison,
                "clean_dice_vs_ground_truth": clean_dice, "corrupted_dice_vs_ground_truth": corrupted_dice,
                "dice_change": corrupted_dice - clean_dice,
                "clean_iou_vs_ground_truth": clean_iou, "corrupted_iou_vs_ground_truth": corrupted_iou,
                "iou_change": corrupted_iou - clean_iou,
            }
        )
        clean_features = extract_regionprops(clean, clean_prediction)
        corrupted_features = extract_regionprops(corrupted, corrupted_prediction)
        clean_summary = task4_numeric_summary(pair.clean_id, clean_prediction, clean_features)
        corrupted_summary = task4_numeric_summary(pair.corrupted_id, corrupted_prediction, corrupted_features)
        clean_summaries[pair.corrupted_id], corrupted_summaries[pair.corrupted_id] = clean_summary, corrupted_summary
        feature_rows.append({"corrupted_id": pair.corrupted_id, "clean_id": pair.clean_id, **compare_features(clean_summary, corrupted_summary)})

    image_frame, segmentation_frame, feature_frame = pd.DataFrame(image_rows), pd.DataFrame(segmentation_rows), pd.DataFrame(feature_rows)
    image_frame.to_csv(output_dir / "image_level_comparison.csv", index=False)
    segmentation_frame.to_csv(output_dir / "segmentation_comparison.csv", index=False)
    feature_frame.to_csv(output_dir / "feature_comparison.csv", index=False)
    save_figure(pairs, clean_images, corrupted_images, clean_predictions, corrupted_predictions, ground_truth, FIGURE_PATH)

    task4_validation = pd.read_csv(TASK4_DIR / "llm_validation.csv").set_index("image_id")
    prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
    llm_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    propagation: list[dict[str, Any]] = []
    corrupted_validations = {}
    for pair in pairs:
        summary = corrupted_summaries[pair.corrupted_id]
        prompt = prompt_template.replace("{NUMERICAL_SUMMARY}", format_task4_summary(summary))
        raw = ollama_generate(prompt, model_name, ollama_url)
        (raw_dir / f"{pair.corrupted_id}_raw.txt").write_text(raw, encoding="utf-8", newline="")
        validation = validate_hybrid_response(raw, summary)
        corrupted_validations[pair.corrupted_id] = validation
        validation_rows.append(
            {
                "corrupted_id": pair.corrupted_id,
                "json_valid": validation.json_valid,
                "schema_valid": validation.schema_valid,
                "image_id_match": validation.image_id_match,
                "object_count_match": validation.object_count_match,
                "mean_area_match": validation.mean_area_match,
                "categorical_values_valid": validation.categorical_values_valid,
                "validation_passed": validation.validation_passed,
            }
        )
        if validation.parsed_json is not None:
            (json_dir / f"{pair.corrupted_id}.json").write_text(json.dumps(validation.parsed_json, indent=2) + "\n", encoding="utf-8")
        (narrative_dir / f"{pair.corrupted_id}.txt").write_text(validation.narrative, encoding="utf-8", newline="")

        clean_json = json.loads((TASK4_DIR / "json_records" / f"{pair.clean_id}.json").read_text(encoding="utf-8"))
        clean_narrative = (TASK4_DIR / "narratives" / f"{pair.clean_id}.txt").read_text(encoding="utf-8")
        corrupted_json = validation.parsed_json
        numerical_changed = any(
            clean_summaries[pair.corrupted_id][field] != corrupted_summaries[pair.corrupted_id][field]
            for field in ("n_objects", "mean_area", "foreground_fraction")
        )
        categories_changed = (
            corrupted_json is not None
            and any(clean_json.get(field) != corrupted_json.get(field) for field in ("density_class", "quality_flag"))
        )
        narrative_text_changed = clean_narrative.strip() != validation.narrative.strip()
        area_relative_change = abs(float(feature_frame.loc[feature_frame.corrupted_id == pair.corrupted_id, "mean_area_percentage_change"].iloc[0]))
        narrative_meaning_changed = bool(
            categories_changed
            or clean_summaries[pair.corrupted_id]["n_objects"] != corrupted_summaries[pair.corrupted_id]["n_objects"]
            or area_relative_change > 1.0
        )
        llm_rows.append(
            {
                "corrupted_id": pair.corrupted_id, "clean_id": pair.clean_id,
                "clean_llm_validation_passed": bool(task4_validation.loc[pair.clean_id, "validation_passed"]),
                "corrupted_llm_validation_passed": validation.validation_passed,
                "clean_n_objects": clean_json.get("n_objects"), "corrupted_n_objects": None if corrupted_json is None else corrupted_json.get("n_objects"),
                "clean_mean_area": clean_json.get("mean_area"), "corrupted_mean_area": None if corrupted_json is None else corrupted_json.get("mean_area"),
                "clean_density_class": clean_json.get("density_class"), "corrupted_density_class": None if corrupted_json is None else corrupted_json.get("density_class"),
                "clean_quality_flag": clean_json.get("quality_flag"), "corrupted_quality_flag": None if corrupted_json is None else corrupted_json.get("quality_flag"),
                "clean_narrative": clean_narrative, "corrupted_narrative": validation.narrative,
                "numerical_measurements_changed": numerical_changed,
                "structured_categories_changed": categories_changed,
                "narrative_text_changed": narrative_text_changed,
                "narrative_meaning_changed": narrative_meaning_changed,
            }
        )
        image_row = image_frame.loc[image_frame.corrupted_id == pair.corrupted_id].iloc[0]
        segment_row = segmentation_frame.loc[segmentation_frame.corrupted_id == pair.corrupted_id].iloc[0]
        feature_row = feature_frame.loc[feature_frame.corrupted_id == pair.corrupted_id].iloc[0]
        image_changed = image_row.mean_absolute_pixel_difference > 1e-8
        mask_changed = segment_row.predicted_mask_pixel_disagreement_fraction > 0
        features_changed = any(abs(float(feature_row[f"{field}_absolute_change"])) > 1e-12 for field in FEATURE_FIELDS if feature_row[f"{field}_absolute_change"] is not None)
        json_changed = corrupted_json is not None and clean_json != corrupted_json
        propagation.append(
            {
                "image_id": pair.corrupted_id,
                "clean_counterpart": pair.clean_id,
                "earliest_detectable_stage": earliest_detectable_stage(image_changed, mask_changed, features_changed, json_changed, narrative_meaning_changed),
                "important_image_level_changes": {
                    "mean_absolute_pixel_difference": image_row.mean_absolute_pixel_difference,
                    "rmse": image_row.rmse,
                    "ssim": image_row.ssim,
                    "mean_intensity_change": image_row.corrupted_mean_intensity - image_row.clean_mean_intensity,
                    "intensity_standard_deviation_change": image_row.corrupted_intensity_standard_deviation - image_row.clean_intensity_standard_deviation,
                },
                "segmentation_dice_change": segment_row.dice_change,
                "important_feature_changes": {
                    "n_objects_change": feature_row.n_objects_absolute_change,
                    "foreground_fraction_change": feature_row.foreground_fraction_absolute_change,
                    "mean_area_change": feature_row.mean_area_absolute_change,
                },
                "json_changes": {
                    "structured_json_changed": json_changed,
                    "density_class_changed": categories_changed and clean_json.get("density_class") != (corrupted_json or {}).get("density_class"),
                    "quality_flag_changed": categories_changed and clean_json.get("quality_flag") != (corrupted_json or {}).get("quality_flag"),
                },
                "narrative_changes": {
                    "text_changed": narrative_text_changed,
                    "meaning_changed_by_numeric_category_rule": narrative_meaning_changed,
                },
            }
        )
        print(f"{pair.corrupted_id}: LLM validation_passed={validation.validation_passed}", flush=True)

    llm_frame = pd.DataFrame(llm_rows)
    llm_frame.to_csv(output_dir / "llm_output_comparison.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(output_dir / "llm_validation.csv", index=False)
    propagation_document = {
        "stage_detection_rule": "first stage with non-zero quantitative change; narrative meaning uses category, object-count, or >1% mean-area change",
        "pairs": propagation,
    }
    (output_dir / "propagation_summary.json").write_text(json.dumps(propagation_document, indent=2) + "\n", encoding="utf-8")
    worst_index = segmentation_frame.dice_change.idxmin()
    overall = {
        "number_of_corrupted_images": len(pairs),
        "number_successfully_paired": sum(pair.exact_pairing and pair.spatially_aligned for pair in pairs),
        "mean_clean_dice": float(segmentation_frame.clean_dice_vs_ground_truth.mean()),
        "mean_corrupted_dice": float(segmentation_frame.corrupted_dice_vs_ground_truth.mean()),
        "mean_dice_change": float(segmentation_frame.dice_change.mean()),
        "worst_dice_degradation": float(segmentation_frame.loc[worst_index, "dice_change"]),
        "image_with_worst_degradation": segmentation_frame.loc[worst_index, "corrupted_id"],
        "number_density_class_changed": int(sum(row["json_changes"]["density_class_changed"] for row in propagation)),
        "number_quality_flag_changed": int(sum(row["json_changes"]["quality_flag_changed"] for row in propagation)),
        "number_llm_validation_failures": int(sum(not result.validation_passed for result in corrupted_validations.values())),
        "earliest_stage_generally_detectable": pd.Series([row["earliest_detectable_stage"] for row in propagation]).mode().iloc[0],
    }
    (output_dir / "robustness_summary.json").write_text(json.dumps(overall, indent=2) + "\n", encoding="utf-8")
    result = {
        "device": str(device),
        "pairings": [{"corrupted_id": pair.corrupted_id, "clean_id": pair.clean_id, "dimensions": list(pair.corrupted_size)} for pair in pairs],
        "overall": overall,
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the optional frozen-model robustness experiment.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    args = parser.parse_args()
    run_robustness(args.root, args.output_dir, args.checkpoint, args.model, args.ollama_url)


if __name__ == "__main__":
    main()
