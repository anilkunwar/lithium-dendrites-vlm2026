# Dataset preparation and morphology analysis

Run the commands below from `vision-language-model/`. The default paths expect simulation results and sampled JSON files in `../phase-field-model/MooseProject/results/` and `../phase-field-model/MooseProject/generated_inputs/`.

## Setup

```bash
python -m pip install -r requirements.txt netCDF4
```

`netCDF4` is needed to read Exodus files. MOOSE is required to produce simulations; Ollama and a compatible vision model are required only for step 2.

## Step 0: convert simulation results

After simulations finish, run:

```bash
python step0_make_dataset_from_exodus.py
```

This script uses settings in its entry point rather than command-line arguments. By default it reads each case's Exodus files, writes images and 256 × 256 interpolated arrays to `data/<case>/`, and copies the matching parameter JSON to `params.json`. Adjust the paths, grid size, sampling interval, or image setting in the script as needed. It expects an `.e` file in each case directory; filter incomplete directories first.

Alternatively, to process completed cases while simulations are running:

```bash
python step0_make_dataset_while_simulating.py --dry-run
python step0_make_dataset_while_simulating.py
```

Use `--help` for paths, variable selection, sampling, and process detection. This alternative exports JPGs and parameter records; use the Exodus conversion script when interpolated `.npy` arrays are also needed. Review its output before rerunning against an existing dataset.

Typical dataset layout:

```text
data/<case>/
  params.json
  image_files/{eta,c,pot}/<variable>_t<time>.jpg
  npy_files/<time>.npy
```

The standard converter stacks interpolated fields in the selected variable order (by default `eta`, `c`, `pot`). Images use per-frame color scaling, so their colors do not necessarily represent comparable absolute values across frames.

## Step 1: classify morphology

```bash
python step1_classify_morphology.py --data data
```

The script decodes `eta` images through the jet colormap, measures the attached deposit front, and classifies cases as `uniform`, `transitional`, or `dendritic`. It also records outcomes such as `stopped_early`, `no_growth`, and `swept`, and flags substantial detached regions for review. Thresholds and sampling options are available through `--help`.

The default output `data/summary/morphology/` contains `morphology.csv`, `morphology.json`, `montage.png`, `metrics.png`, and `params_by_class.png`. Image decoding and thresholds are approximations; inspect flagged cases and perform sensitivity checks before drawing physical conclusions.

## Step 2: vision-language analysis

Start Ollama and install a compatible vision model, then specify its exact local name:

```bash
python step2_vlm_analysis.py --data data --model YOUR_VISION_MODEL --limit 10
```

The script selects eta frames, requests structured descriptions, and compares applicable answers with step 1. Results are saved per case under `<case>/vlm/` and summarized under `data/summary/vlm/`. Use `--cases`, `--outcomes`, `--with-metrics`, or `--overwrite` as needed; see `--help`. Without step 1 results, frames are selected evenly and answers are not checked against morphology metrics. Agreement or schema validation does not establish scientific correctness.

## Conditional diffusion surrogate

See [param_diffusion/README.md](param_diffusion/README.md) for training, held-out evaluation, surrogate validation, and parameter exploration. Its generated images inherit the limitations of the input image color scaling. Candidate findings should be checked with new MOOSE simulations.

## Qwen reasoning on simulation results

See [pf_reasoner/README.md](pf_reasoner/README.md): Qwen3-VL reports grounded events, a Qwen thinking model tests rival mechanisms with measurement tools on the npy fields, a reviewer checks the analysis, and blind forecasts test whether the model understands the growth. Code decides every verdict.
