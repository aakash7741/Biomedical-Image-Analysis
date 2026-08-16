"""Task 1 local multimodal-LLM experiment using Ollama."""

from __future__ import annotations

import argparse
import base64
import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.nuclei_data import DEFAULT_ROOT, NucleiDataset, load_instance_label

MODEL = "llama3.2-vision"
OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OUTPUT = Path("outputs/task1_vlm")
NAIVE_PROMPT_PATH = Path("prompts/task1_naive.txt")
OPTIMISED_PROMPT_PATH = Path("prompts/task1_optimised.txt")
REQUIRED_FIELDS = ("modality", "tissue_type", "notable_features", "image_quality")


@dataclass(frozen=True)
class ImageSelection:
    image_id: str
    nucleus_count: int
    foreground_fraction: float
    median_nucleus_count: float
    median_foreground_fraction: float
    selection_score: float


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    errors: list[str]
    parsed: dict[str, Any] | None


def rank_representative_images(root: Path | str = DEFAULT_ROOT) -> list[ImageSelection]:
    """Rank training images by normalized distance from both dataset medians."""
    dataset = NucleiDataset(root, "train")
    fractions = np.asarray([sample.mask.mean(dtype=np.float64) for sample in dataset])
    counts = np.asarray(
        [int(load_instance_label(paths.label, dataset.size).max()) for paths in dataset.paths],
        dtype=np.int64,
    )
    median_count = float(np.median(counts))
    median_fraction = float(np.median(fractions))
    count_range = float(np.ptp(counts))
    fraction_range = float(np.ptp(fractions))

    ranked: list[ImageSelection] = []
    for paths, count, fraction in zip(dataset.paths, counts, fractions, strict=True):
        count_distance = abs(float(count) - median_count) / count_range
        fraction_distance = abs(float(fraction) - median_fraction) / fraction_range
        score = float(np.hypot(count_distance, fraction_distance))
        ranked.append(
            ImageSelection(
                image_id=paths.sample_id,
                nucleus_count=int(count),
                foreground_fraction=float(fraction),
                median_nucleus_count=median_count,
                median_foreground_fraction=median_fraction,
                selection_score=score,
            )
        )
    return sorted(ranked, key=lambda item: (item.selection_score, item.image_id))


def validate_optimised_response(raw_response: str) -> ValidationResult:
    """Validate JSON syntax and the exact requested top-level schema."""
    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError as error:
        return ValidationResult(False, [f"invalid JSON: {error.msg}"], None)

    if not isinstance(parsed, dict):
        return ValidationResult(False, ["top-level JSON value must be an object"], None)

    errors: list[str] = []
    actual_fields = set(parsed)
    required_fields = set(REQUIRED_FIELDS)
    missing = sorted(required_fields - actual_fields)
    extra = sorted(actual_fields - required_fields)
    if missing:
        errors.append(f"missing fields: {', '.join(missing)}")
    if extra:
        errors.append(f"extra fields: {', '.join(extra)}")
    if "notable_features" in parsed and not isinstance(parsed["notable_features"], list):
        errors.append("notable_features must be a list")
    for field in ("modality", "tissue_type", "image_quality"):
        if field in parsed and not isinstance(parsed[field], str):
            errors.append(f"{field} must be a string")
    return ValidationResult(not errors, errors, parsed)


def compare_responses(raw_responses: list[str]) -> dict[str, Any]:
    """Compare three raw responses, parsed objects, schema results, and fields."""
    if len(raw_responses) != 3:
        raise ValueError("Exactly three optimised responses are required")
    validations = [validate_optimised_response(raw) for raw in raw_responses]
    parsed = [result.parsed for result in validations]
    parsed_identical = all(item is not None for item in parsed) and parsed[1:] == parsed[:-1]

    observed: dict[str, list[Any]] = {}
    differing: list[str] = []
    for field in REQUIRED_FIELDS:
        values = [item.get(field) if isinstance(item, dict) else None for item in parsed]
        observed[field] = values
        if values[1:] != values[:-1]:
            differing.append(field)

    return {
        "raw_responses_textually_identical": raw_responses[1:] == raw_responses[:-1],
        "parsed_json_objects_identical": parsed_identical,
        "fields_differing_across_runs": differing,
        "all_runs_passed_schema_validation": all(result.valid for result in validations),
        "observed_values_by_field": observed,
        "run_validation": [
            {"run": index, "valid": result.valid, "errors": result.errors}
            for index, result in enumerate(validations, start=1)
        ],
    }


def ollama_chat(prompt: str, image_bytes: bytes, model: str = MODEL, base_url: str = OLLAMA_URL) -> str:
    """Send one image/prompt call to Ollama and return its content unchanged."""
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(image_bytes).decode("ascii")],
            }
        ],
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            envelope = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama request failed: HTTP {error.code}: {details}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError(f"Ollama request failed: {error}") from error
    try:
        return envelope["message"]["content"]
    except (KeyError, TypeError) as error:
        raise RuntimeError(f"Unexpected Ollama response envelope: {envelope}") from error


def save_selected_image(root: Path | str, selection: ImageSelection, output_dir: Path) -> Path:
    """Save the selected processed grayscale image without changing the raw file."""
    dataset = NucleiDataset(root, "train")
    sample = next(sample for sample in dataset if sample.sample_id == selection.image_id)
    image_path = output_dir / "selected_image.png"
    Image.fromarray(np.round(sample.image * 255).astype(np.uint8), mode="L").save(image_path)
    return image_path


def run_experiment(
    root: Path | str = DEFAULT_ROOT,
    output_dir: Path | str = DEFAULT_OUTPUT,
    model: str = MODEL,
    base_url: str = OLLAMA_URL,
) -> dict[str, Any]:
    """Select one image, run four real Ollama calls, and save untouched outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selection = rank_representative_images(root)[0]
    selection_path = output_dir / "selected_image.json"
    selection_path.write_text(json.dumps(asdict(selection), indent=2) + "\n", encoding="utf-8")
    image_path = save_selected_image(root, selection, output_dir)
    image_bytes = image_path.read_bytes()

    naive_prompt = NAIVE_PROMPT_PATH.read_text(encoding="utf-8").strip()
    optimised_prompt = OPTIMISED_PROMPT_PATH.read_text(encoding="utf-8").strip()
    naive_response = ollama_chat(naive_prompt, image_bytes, model, base_url)
    (output_dir / "naive_response.txt").write_text(naive_response, encoding="utf-8", newline="")

    raw_responses: list[str] = []
    validations: list[ValidationResult] = []
    for run in range(1, 4):
        raw = ollama_chat(optimised_prompt, image_bytes, model, base_url)
        raw_responses.append(raw)
        (output_dir / f"optimised_run_{run}_raw.txt").write_text(raw, encoding="utf-8", newline="")
        validation = validate_optimised_response(raw)
        validations.append(validation)
        parsed_path = output_dir / f"optimised_run_{run}.json"
        if validation.valid:
            parsed_path.write_text(json.dumps(validation.parsed, indent=2) + "\n", encoding="utf-8")
        elif parsed_path.exists():
            parsed_path.unlink()

    comparison = compare_responses(raw_responses)
    comparison_path = output_dir / "run_comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    return {
        "selection": asdict(selection),
        "naive_response": naive_response,
        "optimised_responses": raw_responses,
        "validations": [asdict(result) for result in validations],
        "comparison": comparison,
        "output_directory": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Task 1 Ollama vision experiment.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    args = parser.parse_args()
    result = run_experiment(args.root, args.output_dir, args.model, args.ollama_url)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
