"""Task 4 frozen U-Net to numerical features to text-only Ollama pipeline."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.classical_segmentation import create_numerical_summary, extract_regionprops
from src.nuclei_data import DEFAULT_ROOT, NucleiDataset
from src.numbers_first_llm import ollama_generate
from src.train_unet import THRESHOLD, dice_metric, iou_metric, threshold_predictions
from src.unet import SmallUNet

CHECKPOINT = Path("models/unet_dice_best.pt")
OUTPUT_DIR = Path("outputs/task4")
FIGURES_DIR = Path("outputs/figures")
PROMPT_PATH = Path("prompts/task4_hybrid.txt")
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_URL = "http://127.0.0.1:11434"
REQUIRED_FIELDS = {"image_id", "n_objects", "mean_area", "density_class", "quality_flag"}
ALLOWED_DENSITY = {"low", "medium", "high", "uncertain"}
ALLOWED_QUALITY = {"acceptable", "caution", "uncertain"}


@dataclass(frozen=True)
class HybridValidation:
    json_valid: bool
    schema_valid: bool
    image_id_match: bool
    object_count_match: bool
    mean_area_match: bool
    categorical_values_valid: bool
    validation_passed: bool
    errors: list[str]
    parsed_json: dict[str, Any] | None
    narrative: str


def load_checkpoint(checkpoint: Path | str = CHECKPOINT, device: torch.device | str = "cpu") -> SmallUNet:
    """Load the validation-selected model without changing its weights."""
    device = torch.device(device)
    saved = torch.load(Path(checkpoint), map_location=device, weights_only=False)
    model = SmallUNet().to(device)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_mask(model: SmallUNet, image: np.ndarray, device: torch.device | str = "cpu") -> np.ndarray:
    """Predict one fixed-threshold binary mask with no test-time augmentation."""
    tensor = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).unsqueeze(0).unsqueeze(0)
    prediction = threshold_predictions(model(tensor.to(device)), THRESHOLD)
    return prediction[0, 0].cpu().numpy().astype(bool)


def task4_numeric_summary(image_id: str, mask: np.ndarray, features: pd.DataFrame) -> dict[str, object]:
    """Map the common measured summary to Task 4's requested column names."""
    common = create_numerical_summary(image_id, mask, features)
    return {
        "image_id": image_id,
        "n_objects": common["number_of_objects"],
        "foreground_fraction": common["foreground_fraction"],
        "mean_area": common["mean_object_area_pixels"],
        "median_area": common["median_object_area_pixels"],
        "area_standard_deviation": common["object_area_standard_deviation_pixels"],
        "mean_eccentricity": common["mean_eccentricity"],
        "mean_solidity": common["mean_solidity"],
        "mean_extent": common["mean_extent"],
        "mean_object_intensity": common["mean_object_intensity"],
        "mean_major_minor_axis_ratio": common["mean_major_minor_axis_ratio"],
    }


def format_task4_summary(summary: dict[str, object]) -> str:
    def measured(key: str) -> str:
        value = summary[key]
        return "unavailable" if value is None else f"{float(value):.6f}"

    return "\n".join(
        [
            f"Image ID: {summary['image_id']}",
            f"Number of objects: {summary['n_objects']}",
            f"Foreground fraction: {measured('foreground_fraction')}",
            f"Mean area: {measured('mean_area')} pixels",
            f"Median area: {measured('median_area')} pixels",
            f"Area standard deviation: {measured('area_standard_deviation')} pixels",
            f"Mean eccentricity: {measured('mean_eccentricity')}",
            f"Mean solidity: {measured('mean_solidity')}",
            f"Mean extent: {measured('mean_extent')}",
            f"Mean object intensity: {measured('mean_object_intensity')}",
            f"Mean major/minor axis ratio: {measured('mean_major_minor_axis_ratio')}",
        ]
    )


def extract_task4_json_and_narrative(raw: str) -> tuple[str, dict[str, Any] | None, str | None]:
    """Extract the first JSON object and the requested paragraph that follows it."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            parsed, length = decoder.raw_decode(raw[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            tail = raw[match.start() + length :]
            # Markdown fences and a JSON-introduction are presentation wrappers, not narrative.
            narrative_lines = [line for line in tail.splitlines() if not line.strip().startswith("```")]
            return "\n".join(narrative_lines).strip(), parsed, None
    return raw.strip(), None, "no valid JSON object found"


def validate_hybrid_response(raw: str, summary: dict[str, object], tolerance: float = 1e-6) -> HybridValidation:
    narrative, parsed, extraction_error = extract_task4_json_and_narrative(raw)
    json_valid = parsed is not None
    errors: list[str] = [] if extraction_error is None else [extraction_error]
    if parsed is None:
        return HybridValidation(False, False, False, False, False, False, False, errors, None, narrative)

    fields = set(parsed)
    schema_valid = fields == REQUIRED_FIELDS
    if not schema_valid:
        missing, extra = sorted(REQUIRED_FIELDS - fields), sorted(fields - REQUIRED_FIELDS)
        if missing:
            errors.append(f"missing fields: {', '.join(missing)}")
        if extra:
            errors.append(f"extra fields: {', '.join(extra)}")
    image_id_match = isinstance(parsed.get("image_id"), str) and parsed.get("image_id") == summary["image_id"]
    object_value = parsed.get("n_objects")
    object_count_match = isinstance(object_value, int) and not isinstance(object_value, bool) and object_value == summary["n_objects"]
    area_value = parsed.get("mean_area")
    expected_area = summary["mean_area"]
    mean_area_match = (
        isinstance(area_value, (int, float))
        and not isinstance(area_value, bool)
        and expected_area is not None
        and math.isclose(float(area_value), float(expected_area), rel_tol=0.0, abs_tol=tolerance)
    )
    categorical_values_valid = parsed.get("density_class") in ALLOWED_DENSITY and parsed.get("quality_flag") in ALLOWED_QUALITY
    checks = (schema_valid, image_id_match, object_count_match, mean_area_match, categorical_values_valid)
    labels = ("schema invalid", "image_id mismatch", "n_objects mismatch", "mean_area mismatch", "invalid categorical value")
    errors.extend(label for label, passed in zip(labels, checks, strict=True) if not passed)
    return HybridValidation(json_valid, *checks, all(checks), errors, parsed, narrative)


def aggregate_valid_records(validations: list[HybridValidation]) -> pd.DataFrame:
    """Use only fully validated structured JSON records as final records."""
    columns = ["image_id", "n_objects", "mean_area", "density_class", "quality_flag"]
    records = [result.parsed_json for result in validations if result.validation_passed]
    return pd.DataFrame(records, columns=columns)


def select_test_examples(metrics: pd.DataFrame) -> list[str]:
    ordered = metrics.sort_values(["dice", "image_id"]).reset_index(drop=True)
    median = float(metrics.dice.median())
    candidates = metrics.assign(distance=(metrics.dice - median).abs().round(12)).sort_values(["distance", "image_id"])
    return [str(ordered.iloc[0].image_id), str(candidates.iloc[0].image_id), str(ordered.iloc[-1].image_id)]


def create_audit_record(
    image_id: str,
    metrics_row: dict[str, Any],
    numeric_summary: dict[str, Any],
    validation: HybridValidation,
    mask_path: Path,
) -> dict[str, Any]:
    return {
        "image_id": image_id,
        "preprocessing_metadata": {
            "colour_conversion": "grayscale",
            "size": [256, 256],
            "dtype": "float32",
            "range": [0.0, 1.0],
            "tensor_shape": [1, 1, 256, 256],
            "test_time_augmentation": False,
        },
        "model_checkpoint": str(CHECKPOINT),
        "probability_threshold": THRESHOLD,
        "predicted_mask_path": str(mask_path),
        "segmentation_dice": metrics_row["dice"],
        "segmentation_iou": metrics_row["iou"],
        "numerical_feature_summary": numeric_summary,
        "structured_llm_json": validation.parsed_json,
        "llm_validation_result": {
            key: value for key, value in asdict(validation).items() if key not in {"parsed_json", "narrative"}
        },
        "narrative": validation.narrative,
        "prompt_file": str(PROMPT_PATH),
        "llm_model_name": OLLAMA_MODEL,
    }


def save_test_figure(dataset: NucleiDataset, predictions: dict[str, np.ndarray], metrics: pd.DataFrame, output_path: Path) -> None:
    samples = {sample.sample_id: sample for sample in dataset}
    selected = select_test_examples(metrics)
    labels = ("Lowest test Dice", "Median test Dice", "Highest test Dice")
    figure, axes = plt.subplots(3, 3, figsize=(7.5, 7.5), constrained_layout=True)
    for row, image_id in enumerate(selected):
        sample = samples[image_id]
        score = float(metrics.loc[metrics.image_id == image_id, "dice"].iloc[0])
        for column, displayed in enumerate((sample.image, sample.mask, predictions[image_id])):
            axes[row, column].imshow(displayed, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row, column].set_axis_off()
        if row == 0:
            for column, title in enumerate(("Input", "Ground truth", "U-Net prediction")):
                axes[row, column].set_title(title)
        axes[row, 0].text(-0.07, 0.5, f"{labels[row]}\n{image_id}\nDice={score:.4f}", transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def run_hybrid_pipeline(
    root: Path | str = DEFAULT_ROOT,
    output_dir: Path | str = OUTPUT_DIR,
    figures_dir: Path | str = FIGURES_DIR,
    checkpoint: Path | str = CHECKPOINT,
    model_name: str = OLLAMA_MODEL,
    ollama_url: str = OLLAMA_URL,
) -> dict[str, Any]:
    output_dir, figures_dir = Path(output_dir), Path(figures_dir)
    mask_dir, props_dir = output_dir / "predicted_masks", output_dir / "regionprops"
    raw_dir, json_dir, narrative_dir = output_dir / "llm_raw", output_dir / "json_records", output_dir / "narratives"
    for directory in (output_dir, mask_dir, props_dir, raw_dir, json_dir, narrative_dir):
        directory.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(checkpoint, device)
    dataset = NucleiDataset(root, "test")
    predictions: dict[str, np.ndarray] = {}
    metrics_rows: list[dict[str, Any]] = []
    numeric_rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}

    # Freeze and save every prediction before calculating reporting metrics or calling the LLM.
    for sample in dataset:
        prediction = predict_mask(model, sample.image, device)
        predictions[sample.sample_id] = prediction
        Image.fromarray(prediction.astype(np.uint8) * 255, mode="L").save(mask_dir / f"{sample.sample_id}_mask.png")
        features = extract_regionprops(sample.image, prediction)
        features.to_csv(props_dir / f"{sample.sample_id}_regionprops.csv", index=False)
        summary = task4_numeric_summary(sample.sample_id, prediction, features)
        summaries[sample.sample_id] = summary
        numeric_rows.append(summary)

    for sample in dataset:
        prediction_tensor = torch.from_numpy(predictions[sample.sample_id]).unsqueeze(0).unsqueeze(0)
        target_tensor = torch.from_numpy(sample.mask.astype(bool)).unsqueeze(0).unsqueeze(0)
        metrics_rows.append(
            {
                "image_id": sample.sample_id,
                "dice": float(dice_metric(prediction_tensor, target_tensor).item()),
                "iou": float(iou_metric(prediction_tensor, target_tensor).item()),
                "predicted_foreground_fraction": float(predictions[sample.sample_id].mean()),
                "ground_truth_foreground_fraction": float(sample.mask.mean()),
            }
        )

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(output_dir / "test_segmentation_metrics.csv", index=False)
    segmentation_summary = {
        "mean_dice": float(metrics.dice.mean()), "median_dice": float(metrics.dice.median()),
        "minimum_dice": float(metrics.dice.min()), "maximum_dice": float(metrics.dice.max()),
        "mean_iou": float(metrics.iou.mean()), "median_iou": float(metrics.iou.median()),
        "minimum_iou": float(metrics.iou.min()), "maximum_iou": float(metrics.iou.max()),
    }
    (output_dir / "test_segmentation_summary.json").write_text(json.dumps(segmentation_summary, indent=2) + "\n", encoding="utf-8")
    numeric_frame = pd.DataFrame(numeric_rows)
    numeric_frame.to_csv(output_dir / "per_image_numeric_summaries.csv", index=False)
    save_test_figure(dataset, predictions, metrics, figures_dir / "task4_test_examples.png")

    prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
    validations: list[HybridValidation] = []
    validation_rows: list[dict[str, Any]] = []
    validation_by_id: dict[str, HybridValidation] = {}
    for summary in numeric_rows:
        image_id = str(summary["image_id"])
        prompt = prompt_template.replace("{NUMERICAL_SUMMARY}", format_task4_summary(summary))
        raw = ollama_generate(prompt, model_name, ollama_url)
        (raw_dir / f"{image_id}_raw.txt").write_text(raw, encoding="utf-8", newline="")
        validation = validate_hybrid_response(raw, summary)
        validations.append(validation)
        validation_by_id[image_id] = validation
        if validation.parsed_json is not None:
            (json_dir / f"{image_id}.json").write_text(json.dumps(validation.parsed_json, indent=2) + "\n", encoding="utf-8")
        (narrative_dir / f"{image_id}.txt").write_text(validation.narrative, encoding="utf-8", newline="")
        validation_rows.append(
            {
                "image_id": image_id,
                "json_valid": validation.json_valid,
                "schema_valid": validation.schema_valid,
                "image_id_match": validation.image_id_match,
                "object_count_match": validation.object_count_match,
                "mean_area_match": validation.mean_area_match,
                "categorical_values_valid": validation.categorical_values_valid,
                "validation_passed": validation.validation_passed,
            }
        )
        print(f"{image_id}: LLM validation_passed={validation.validation_passed}", flush=True)

    validation_frame = pd.DataFrame(validation_rows)
    validation_frame.to_csv(output_dir / "llm_validation.csv", index=False)
    final_records = aggregate_valid_records(validations)
    final_records.to_csv(output_dir / "hybrid_test_records.csv", index=False)
    detailed = final_records.merge(numeric_frame, on=["image_id", "n_objects", "mean_area"], how="left").merge(
        metrics[["image_id", "dice", "iou"]], on="image_id", how="left"
    ).merge(validation_frame[["image_id", "validation_passed"]], on="image_id", how="left")
    detailed.to_csv(output_dir / "hybrid_test_records_detailed.csv", index=False)

    selected = select_test_examples(metrics)
    audit_id = selected[1]
    audit = create_audit_record(
        audit_id,
        metrics.loc[metrics.image_id == audit_id].iloc[0].to_dict(),
        summaries[audit_id],
        validation_by_id[audit_id],
        mask_dir / f"{audit_id}_mask.png",
    )
    (output_dir / "example_audit_record.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    result = {
        "device": str(device),
        "image_ids": metrics.image_id.tolist(),
        "segmentation_summary": segmentation_summary,
        "selected_examples": {"lowest": selected[0], "median": selected[1], "highest": selected[2]},
        "validated_llm_records": int(validation_frame.validation_passed.sum()),
        "failed_llm_image_ids": validation_frame.loc[~validation_frame.validation_passed, "image_id"].tolist(),
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen Task 4 hybrid test pipeline.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    args = parser.parse_args()
    run_hybrid_pipeline(args.root, args.output_dir, args.figures_dir, args.checkpoint, args.model, args.ollama_url)


if __name__ == "__main__":
    main()
