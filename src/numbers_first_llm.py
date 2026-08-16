"""Task 2 numbers-first interpretation using the local Ollama text model."""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.classical_segmentation import DEFAULT_OUTPUT, format_numerical_summary

MODEL = "llama3.1:8b"
OLLAMA_URL = "http://127.0.0.1:11434"
PROMPT_PATH = Path("prompts/task2_numbers_first.txt")
SUMMARY_PATH = DEFAULT_OUTPUT / "representative_numerical_summary.json"
ALLOWED_DENSITY = {"low", "medium", "high", "uncertain"}
ALLOWED_REGULARITY = {"regular", "mixed", "irregular", "uncertain"}
ALLOWED_QUALITY = {"acceptable", "caution", "uncertain"}
REQUIRED_FIELDS = {"n_objects", "density_class", "shape_regularity", "quality_flag"}


@dataclass(frozen=True)
class NumbersFirstValidation:
    valid: bool
    errors: list[str]
    narrative: str
    parsed_json: dict[str, Any] | None


def extract_narrative_and_json(raw: str) -> tuple[str, dict[str, Any] | None, str | None]:
    """Separate narrative from the first decodable JSON object without rewriting it."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            parsed, length = decoder.raw_decode(raw[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            narrative = (raw[: match.start()] + raw[match.start() + length :]).strip()
            return narrative, parsed, None
    return raw.strip(), None, "no valid JSON object found"


def validate_numbers_first_response(raw: str, measured_object_count: int) -> NumbersFirstValidation:
    narrative, parsed, extraction_error = extract_narrative_and_json(raw)
    if parsed is None:
        return NumbersFirstValidation(False, [extraction_error or "invalid JSON"], narrative, None)

    errors: list[str] = []
    fields = set(parsed)
    missing = sorted(REQUIRED_FIELDS - fields)
    extra = sorted(fields - REQUIRED_FIELDS)
    if missing:
        errors.append(f"missing fields: {', '.join(missing)}")
    if extra:
        errors.append(f"extra fields: {', '.join(extra)}")
    value = parsed.get("n_objects")
    if not isinstance(value, int) or isinstance(value, bool):
        errors.append("n_objects must be an integer")
    elif value != measured_object_count:
        errors.append(f"n_objects must equal measured count {measured_object_count}, got {value}")
    if parsed.get("density_class") not in ALLOWED_DENSITY:
        errors.append("density_class is not an allowed category")
    if parsed.get("shape_regularity") not in ALLOWED_REGULARITY:
        errors.append("shape_regularity is not an allowed category")
    if parsed.get("quality_flag") not in ALLOWED_QUALITY:
        errors.append("quality_flag is not an allowed category")
    return NumbersFirstValidation(not errors, errors, narrative, parsed)


def ollama_generate(prompt: str, model: str = MODEL, base_url: str = OLLAMA_URL) -> str:
    """Send text only to Ollama and return the model response unchanged."""
    payload = {"model": model, "prompt": prompt, "stream": False}
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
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
        return envelope["response"]
    except (KeyError, TypeError) as error:
        raise RuntimeError(f"Unexpected Ollama response envelope: {envelope}") from error


def build_comparison(
    summary: dict[str, Any], validation: NumbersFirstValidation
) -> dict[str, Any]:
    """Build a traceable Task 1/Task 2 artifact without inventing VLM output."""
    return {
        "task1_image_id": summary["image_id"],
        "direct_vlm_status": "unavailable_runtime_error",
        "task2_measured_object_count": summary["number_of_objects"],
        "foreground_fraction": summary["foreground_fraction"],
        "numerical_shape_features": {
            "mean_eccentricity": summary["mean_eccentricity"],
            "mean_solidity": summary["mean_solidity"],
            "mean_extent": summary["mean_extent"],
            "mean_major_minor_axis_ratio": summary["mean_major_minor_axis_ratio"],
        },
        "numbers_first_narrative": validation.narrative,
        "numbers_first_json": validation.parsed_json,
        "all_claims_can_be_traced_to_numerical_inputs": validation.valid,
        "traceability_basis": (
            "Schema categories and exact object count validated against the supplied numerical summary"
            if validation.valid
            else "Response failed numerical/schema validation"
        ),
    }


def run_numbers_first(
    summary_path: Path | str = SUMMARY_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT,
    model: str = MODEL,
    base_url: str = OLLAMA_URL,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    template = PROMPT_PATH.read_text(encoding="utf-8")
    prompt = template.replace("{NUMERICAL_SUMMARY}", format_numerical_summary(summary))
    raw = ollama_generate(prompt, model, base_url)
    (output_dir / "numbers_first_raw.txt").write_text(raw, encoding="utf-8", newline="")

    validation = validate_numbers_first_response(raw, int(summary["number_of_objects"]))
    if validation.parsed_json is not None:
        (output_dir / "numbers_first.json").write_text(
            json.dumps(validation.parsed_json, indent=2) + "\n", encoding="utf-8"
        )
    validation_record = {
        "valid": validation.valid,
        "errors": validation.errors,
        "measured_object_count": summary["number_of_objects"],
        "narrative": validation.narrative,
    }
    (output_dir / "numbers_first_validation.json").write_text(
        json.dumps(validation_record, indent=2) + "\n", encoding="utf-8"
    )
    comparison = build_comparison(summary, validation)
    (output_dir / "task1_task2_comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    result = {"raw_response": raw, "validation": asdict(validation), "comparison": comparison}
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Task 2 numbers-first Ollama experiment.")
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    args = parser.parse_args()
    run_numbers_first(args.summary, args.output_dir, args.model, args.ollama_url)


if __name__ == "__main__":
    main()
