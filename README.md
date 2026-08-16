# Biomedical Image Analysis Assignment

This project implements a local hybrid biomedical image-analysis pipeline for fluorescence microscopy images of nuclei.

The work includes:

- image preprocessing and EDA
- classical Otsu segmentation
- morphological cleanup
- connected-component analysis
- `regionprops_table` feature extraction
- local LLM interpretation with Ollama
- U-Net segmentation in PyTorch
- loss comparison using BCE, Dice, and BCE+Dice
- test-set hybrid pipeline
- robustness testing using corrupted images

The project is for educational use only and is not intended for clinical use.

## Project structure

```text
project/
│
├── data/
│   └── raw/
│       └── nuclei_dataset/
│
├── models/
│   ├── unet_bce_best.pt
│   ├── unet_dice_best.pt
│   └── unet_bce_dice_best.pt
│
├── outputs/
│   ├── figures/
│   ├── task1_vlm/
│   ├── task2/
│   ├── task3/
│   ├── task4/
│   ├── robustness/
│   
│
├── prompts/
│   ├── task1_naive.txt
│   ├── task1_optimised.txt
│   ├── task2_numbers_first.txt
│   └── task4_hybrid.txt
│
├── src/
│   ├── nuclei_data.py
│   ├── eda.py
│   ├── vlm_description.py
│   ├── classical_segmentation.py
│   ├── numbers_first_llm.py
│   ├── unet.py
│   ├── train_unet.py
│   ├── hybrid_pipeline.py
│   └── robustness.py
│
├── tests/
│   ├── test_nuclei_data.py
│   ├── test_eda.py
│   ├── test_vlm_description.py
│   ├── test_robustness.py
│   └── other project tests
│
├── requirements.txt
└── report
└── README.md

```

## Dataset

The dataset contains fluorescence microscopy images of nuclei.

The available standard splits are:

- Training: 80 images
- Validation: 20 images
- Test: 12 images

The images are RGB PNG files with size `256 x 256`.

The dataset also contains:

- binary segmentation masks
- instance-label images
- four corrupted test images used for robustness testing

The original files under `data/raw/` are kept unchanged.

## Environment setup

Python 3.11 is recommended.

Create a virtual environment:

```powershell
python -m venv work\eda-venv
```

Activate it on Windows:

```powershell
work\eda-venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Ollama setup

This project uses local Ollama models.

The text-based LLM stages use:

```text
llama3.1:8b
```

Check installed models with:

```powershell
ollama list
```

If required, install the model with:

```powershell
ollama pull llama3.1:8b
```

The Task 1 vision experiment was designed to use:

```text
llama3.2-vision
```

In the current Windows environment, the model could not be loaded because the Ollama runtime returned an `mllama` architecture loading error. No Task 1 VLM response was fabricated.

## Running the project

Run the commands below from the project root.

### Task 1 - EDA

```powershell
python -m src.eda
```

This generates:

- representative image samples
- grayscale intensity histogram
- EDA summary statistics

Main outputs:

```text
outputs/eda_summary.json
outputs/figures/task1_sample_images.png
outputs/figures/task1_intensity_histogram.png
```

### Task 1 - VLM experiment

```powershell
python -m src.vlm_description
```

This script:

- selects a representative training image
- runs the naive and optimised prompts
- validates the structured output
- compares repeated runs

The implementation is complete, but the local `llama3.2-vision` model could not run in the current Ollama environment.

## Task 2 - Classical segmentation

Run:

```powershell
python -m src.classical_segmentation
```

This performs:

- Otsu thresholding
- morphological cleanup
- validation Dice and IoU calculation
- connected-component analysis
- `regionprops_table` feature extraction

The cleanup settings used were:

```text
minimum object size = 16 pixels
maximum filled-hole size = 16 pixels
connectivity = 2
```

### Task 2 - Numbers-first LLM

Run:

```powershell
python -m src.numbers_first_llm
```

The LLM receives only numerical measurements derived from segmentation.

It does not receive the image.

The model used is:

```text
llama3.1:8b
```

## Task 3 - U-Net training

Run:

```powershell
python -m src.train_unet
```

Training configuration:

```text
Architecture: compact 3-level U-Net
Parameters: 481,745
Epochs: 30
Batch size: 4
Learning rate: 0.001
Optimizer: Adam
Prediction threshold: 0.5
Seed: 42
```

Three loss functions are compared:

- BCE
- Dice loss
- BCE + Dice

The best validation model was the Dice-loss U-Net.

Saved model:

```text
models/unet_dice_best.pt
```

## Task 4 - Hybrid pipeline

Run:

```powershell
python -m src.hybrid_pipeline
```

The pipeline is:

```text
test image
-> grayscale preprocessing
-> U-Net prediction
-> connected components
-> regionprops features
-> numerical summary
-> local LLM JSON
-> narrative
-> aggregate CSV
```

Main output:

```text
outputs/task4/hybrid_test_records.csv
```

The structured JSON record is treated as the authoritative output.

## Robustness experiment

Run:

```powershell
work\eda-venv\Scripts\python.exe -m src.robustness
```

The robustness experiment compares clean and corrupted versions of test images.

It evaluates:

- image-level differences
- segmentation performance
- feature changes
- LLM structured output changes
- narrative changes

Main figure:

```text
outputs/figures/robustness_propagation.png
```

## Main results

### Classical Otsu validation

```text
Cleaned Otsu mean Dice: 0.9782
Cleaned Otsu mean IoU:  0.9573
```

### U-Net validation

```text
BCE mean Dice:       0.9910
Dice mean Dice:      0.9923
BCE+Dice mean Dice:  0.9915
```

The Dice-loss model achieved the highest validation performance.

### U-Net standard test

```text
Mean Dice: 0.9921
Mean IoU:  0.9843
```

### Robustness

Across four corrupted images:

```text
Mean clean Dice:      0.9935
Mean corrupted Dice:  0.5138
```

Low-contrast corruption caused the largest performance drop.

## Testing

Run the full unit-test suite from the project root:

```powershell
python -m unittest discover tests
```

At the end of development:

```text
32 tests passed
```

The tests cover:

- dataset validation
- preprocessing
- EDA
- segmentation metrics
- U-Net input/output shape
- loss functions
- JSON validation
- hybrid pipeline logic
- robustness comparisons

## Important notes

- `data/raw/` is never modified by the processing pipeline.
- Training and validation data are kept separate from the test set.
- The test set is not used for model selection.
- The LLM does not receive images in the numbers-first and hybrid stages.
- Failed LLM records are preserved rather than silently corrected.
- The system is not suitable for clinical diagnosis or clinical decision-making.

## Reproducibility order

A complete run can be performed in this order:

```powershell
python -m src.eda
python -m src.vlm_description
python -m src.classical_segmentation
python -m src.numbers_first_llm
python -m src.train_unet
python -m src.hybrid_pipeline
work\eda-venv\Scripts\python.exe -m src.robustness
python -m unittest discover tests
```

The Task 1 vision step may fail in the current Ollama Windows environment, as described above.
