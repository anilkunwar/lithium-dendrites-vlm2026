# Q-EFI: morphology-conditioned concentration generation

A research prototype for sampling possible concentration fields given phase-field morphology. Its conditional DDPM accepts numerical eta or paired eta JPGs as input; Labels can be absolute numerical concentration fields or approximate relative fields decoded from JPGs. A separate optional Qwen/Ollama command proposes regions to inspect from morphology. Qwen's output is not integrated into generation or used as scientific evidence.

## Data and assumptions

Input layout matches the existing Exodus converter:

```
data/<case>/params.json
data/<case>/npy_files/<time>.npy
```

If using numerical labels, each array must have shape `(H,W,C)` with eta in channel 0 and absolute concentration in channel 1, as in the converter's default variable order. Row 0 is ymin; column 0 is xmin. Check the original conversion settings and units yourself; altered variable orders are not auto-detected. Only finite arrays are accepted. Frames are sampled independently during training, except `--history` provides the preceding eta frames. The model also sees the current numeric time. Parameter values are included **only** when explicitly requested with `--params`; use only values available in the intended application. Boundary conditions are not encoded automatically.

Cases are assigned to training, validation and test splits before normalization. At least three independent groups are required. If cases share seeds, initial conditions or a counterfactual family, provide `--groups groups.json`: a JSON object mapping *every* case name to its family ID. All members of a family stay in one split. Without this file each case is treated as independent, which may leak related cases across splits. Split membership and train-only normalization are stored in the checkpoint and config.json. Changing a dataset after training invalidates this guarantee.

## Install

Python 3 with NumPy, SciPy, PyTorch, Pillow and Matplotlib. Install PyTorch using the build appropriate for your machine, then `pip install numpy scipy matplotlib pillow`. Qwen additionally requires a running Ollama server and an installed vision-capable model.

## JPG morphology input

To train with the converter's morphology images, add `--input-source jpg` to `train`. Each numerical frame must have the paired file `data/<case>/image_files/eta/eta_t<time to 6 decimals>.jpg`, as produced by `step0_make_dataset_from_exodus.py`. Images are read as RGB, resized to the numerical grid and flipped vertically to align with the arrays. This assumes the image covers the same domain without margins. Check alignment for your data. The RGB image is used directly, not decoded as absolute eta: converter JPG colors are scaled separately per frame and JPEG compression changes values. With numeric labels, the evaluation mask and concentration truth come from `.npy`; with JPG labels both are approximate values decoded from the images.

With JPG-only cases, provide both eta and c images at the same times. The default `--target-source auto` selects numeric labels if available; otherwise with `--input-source jpg` it selects JPG labels. Use `--target-source jpg` to choose JPG labels explicitly. A jet lookup decodes c colors into approximate **per-frame relative values**, not absolute concentration. Independent color scaling and JPEG compression prevent recovery of absolute values or reliable comparisons of their magnitude across frames. The eta >= 0.5 mask is similarly approximate and can be invalid if eta does not span the assumed range. Input images must be unannotated jet plots of the same domain, without color bars or margins. The model learns relative image patterns only; this mode cannot establish absolute depletion. `qwen --frame` also accepts a JPG, JPEG or PNG directly and does not require a paired `.npy`. A checkpoint records its input source; a model trained with numeric eta cannot be switched to JPG at evaluation without retraining. The current generator evaluates paired eta/c JPG cases; it does not yet have a standalone eta-only inference command.

## Noise schedule and baseline

New runs use a cosine DDPM schedule; with 100 steps, terminal alpha-bar is approximately 2.4e-7, so the final training distribution is close to the standard-normal sampling start. For JPG targets, each denoising step clips the predicted clean relative field to [0,1] before calculating the reverse mean. This range constraint is an assumption about decoded jet values, not evidence that the generated field is physically correct. Numeric targets are not clipped.

The training checkpoint contains a mean-field baseline constructed from training cases only: average frames within each case, then average the case means. Evaluation reports `baseline_mae` and `baseline_rmse` on the same frames and eta mask as the generated mean. This baseline does not provide predictive intervals. Compare the model with it before claiming an improvement.

Old checkpoints are still evaluated using their original linear schedule, with a warning; the new schedule requires retraining. A new run refuses to overwrite an existing run. JPG values and intervals remain relative to each frame's color scale, and clipping does not make them absolute or calibrated.

## Train and evaluate

Run from the repository root:

```bash
python 'generative AI/qefi/qefi.py' train \
  --data vision-language-model/data --output 'generative AI/qefi/runs/cosine' \
  --groups groups.json --params POT_LEFT --history 3 --size 64 --epochs 30

python 'generative AI/qefi/qefi.py' evaluate \
  --checkpoint 'generative AI/qefi/runs/cosine/best.pt' \
  --output 'generative AI/qefi/runs/cosine/test' --split test --samples 50

python 'generative AI/qefi/qefi.py' plot \
  --result 'generative AI/qefi/runs/cosine/test/CASE/00002.npz' --output comparison.png
```

`--groups` and `--params` may be omitted if cases truly are independent and no parameters are assumed known. Use `--history 1` for the single-frame experiment. The comparison uses the same split seed and group mapping across runs. `--size 0` retains the native size; frames in a batch must then have identical shapes. CPU execution can be slow; `--device cuda` requests a GPU. Training selects the checkpoint using fixed-noise validation diffusion loss, not test metrics. `--help` lists all options.

Evaluation produces per-frame `.npz` files and `metrics.json`, with MAE, RMSE, empirical 90% interval coverage and interval width over pixels with eta < 0.5. The summary averages within cases first, then across cases. Coverage compares held-out simulated fields with model sample quantiles; it does not itself establish calibration. Sampling error may be large with few samples. The eta mask is an operational convention; check the phase convention for your dataset.

## Optional Qwen interpretation

```bash
python 'generative AI/qefi/qefi.py' qwen \
  --frame vision-language-model/data/CASE/npy_files/TIME.npy \
  --model YOUR_OLLAMA_VISION_MODEL --output qwen_response.txt
```

Only an eta image and the question are sent to the configured Ollama endpoint (`--url`, default localhost); the hidden c/pot channels are not sent. The result is raw, unvalidated model text. The suggested coordinates and claims require human/numerical checks. Avoid sending sensitive inputs to a remote endpoint without authorization.

## Scope and limitations

This is a minimal feasibility implementation, **not** a validated scientific model. It implements conditional field generation, grouped splitting, evaluation, plots and an optional standalone Qwen prompt. It does not yet implement deterministic/nearest-neighbor baselines, Qwen tool calls, automatic coordinate verification, measurement selection or conditioning on sparse measurements, PDE/boundary residuals, confidence calibration, experimental-domain adaptation, or inference from a real microscopy image. It also does not generate potential. Sampling is unconditional on sparse concentration measurements. Mean-field errors alone cannot demonstrate physical correctness; Qwen descriptions and DDPM diversity do not establish causal mechanisms or calibrated uncertainty. Do not treat generated fields as measured experimental data.

## Local tip and far-field analysis

Analyze saved evaluation results without retraining or regenerating samples:

```bash
python 'generative AI/qefi/analyze_local.py' \
  --results 'generative AI/qefi/runs/jpg_cosine/test' \
  --output 'generative AI/qefi/runs/jpg_cosine/local_analysis'
```

This produces `summary.json` (equal weight per case after averaging eligible frames), `frames.csv`, `tips.csv`, and `skipped.json`. It identifies the deposit connected to the left edge, tracks the rightmost occupied pixel in each row, smooths that front and detects peaks by prominence. Frames lacking an attached deposit in any row are skipped. A detected peak is a geometric candidate, not an independently validated physical dendrite. Rows 0 and H-1 cannot be detected as peaks, detached islands are ignored, and front tracking assumes deposition grows from the left.

The tip region is the union of boxes within ±3 rows and 1–6 columns ahead of each detected tip, restricted to eta < 0.5. The far region is the eta < 0.5 area at least 10 columns ahead of its own row's front. Regions may overlap, and distances are pixels on the saved evaluation grid, not micrometres. Metrics use the generated **mean** and include MAE, signed bias (generated minus reference), RMSE, interval coverage and width. For each tip, `tips.csv` also gives the positions and difference in values of the maximum reference and generated pixels within the same box, and the error at the reference maximum. These maxima may be unstable in flat fields; they are not automatically physical concentration peaks. No-tip frames contribute to far-field statistics but not tip statistics. `eligible_cases` can therefore differ between regions; compare matched cases if needed.

Adjust `--prominence`, `--min-spacing`, `--smooth`, `--tip-radius`, `--tip-ahead` and `--far-distance` for sensitivity checks (`--help`). JPG eta masks and relative c have the limitations above, including per-frame scaling. The uncalibrated interval is taken from the saved model samples. High/low labels and MAE are relative image values, not absolute concentration or proof of a physical mechanism.
