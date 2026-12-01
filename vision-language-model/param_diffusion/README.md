# param_diffusion

Conditional diffusion model: (simulation parameters, physical time) → the step0 JPG images of
eta, c, and pot at that time (stacked RGB, 9 channels; choose with `--variables`). Each time
with a JPG for every variable is one training sample. The condition is the
z-scored `params.json` values (log10 for `ko` and `Noise`) plus Fourier features of
log1p(t)/log1p(t_max). An MLP embeds it and adds it to the diffusion timestep embedding of a
diffusers `UNet2DModel`. Training uses v-prediction, a cosine noise schedule, EMA weights, and
condition dropout for classifier-free guidance. Sampling uses DDIM.

Input: `data/<case>/image_files/<var>/<var>_t<time>.jpg` plus `data/<case>/params.json`
(both written by step0). The JPGs are resized to `--size` (default 128) and scaled to [-1, 1].
step0 colors each JPG on its own scale (`tripcolor` without vmin/vmax), so the colors are
relative to the frame. The model learns the images, not absolute field values.

```bash
pip install -r requirements.txt
python train.py --data ../data --output runs/basev2
python plots.py runs/basev2
python evaluate.py --run runs/basev2                  # whole test set in one command
python test.py --run runs/basev2 --case ../data/case_002 --num-samples 4
python test.py --run runs/basev2 --params new_params.json --times 0 25 50 75 100
# outputs: runs/basev2/test/<name>/images/<var>/<var>_t<time>_s<k>.png
```

## Training metrics (`runs/<name>`)

- `metrics_train.csv`: loss, lr, and gradient norm, averaged over each `--log-every` steps.
- `metrics_eval.csv`: computed every `--eval-every` steps with the EMA weights:
  - `val_loss` and `train_loss_fixed`: diffusion loss with fixed timesteps and noise, so values
    are comparable across steps. A growing gap between them means overfitting.
  - `rmse_<var>` and `psnr_<var>`: RGB error of DDIM samples compared with the simulated JPGs
    on validation samples.
  - `eta_iou` (eta ≥ 0.5) and `front_err` (mean front position / width): computed after the eta
    image is decoded back through the jet colormap.
- `training_curves.png` (redrawn after each evaluation) and `samples/step_*.png`.
- `best_model/` (lowest `val_loss`), `final_model/`, and `checkpoints/last.pt` (`--resume`).

## Train / val / test split

`split.json` lists the times of every case in each role:

- **train**: used for training.
- **val**: selects `best_model` (lowest `val_loss`), so its scores are slightly optimistic.
- **test**: never used during training. Report final performance on this split.

With ≥ 2 cases, whole cases are held out: `--test-cases` / `--val-cases`, otherwise a random
`--test-frac` / `--val-frac` (default 10 % each, at least one case each). This tests
generalization to new parameters. With a single case, the parameters are constant and the
model learns only the time dependence. In that case, frames are held out instead: frame i with
i % `--frame-every` == 0 is val, and i % n == n // 2 is test. The first and last frames are
always training frames. This tests interpolation in time only.

## Overall evaluation

`evaluate.py` generates `--num-samples` images (default 4) for every (case, time) of a split
and writes these files to `<run>/eval_<split>/`:

- `summary.json`: mean, std, and median of each metric.
- `per_case.csv` and `per_sample.csv`.
- `metrics_vs_time.png` and `worst_cases.png`.

It also reports two references:

- **prev_frame** baseline: the previous simulated frame used as the prediction. The model
  should clearly beat it.
- **sample spread**: the RGB RMSE between samples of the same condition.

A single sample is one draw from a stochastic model: with the noise term, the dendrite
pattern of a simulation is not unique. Use `--num-samples` and compare statistics such as
`front_err`, not just the pixel RMSE.

## Validation and exploration with Qwen

```bash
python validate_surrogate.py --run runs/base --samples 8 --max-times 10 --sweep POT_LEFT
python explore_agent.py --run runs/base --axes POT_LEFT Noise --goal-file ../goals/uniform_growth.json --t-eval 20000
```

`validate_surrogate.py` generates `--samples` images per (held-out case, frame time), decodes eta from the jet
colors and compares step1's morphology metrics with the simulated JPGs. Code decides pass/fail: class agreement
at the last time, error against the MOOSE seed-to-seed spread (needs cases that differ only in `seed`), interval
coverage, `front_monotonic` (each time is generated independently, so the front can move back), and with `--sweep`
the direction of a parameter's effect. It also reports param_diffusion's image metrics and the trusted fraction
of each case's duration. Qwen (Ollama) then compares MOOSE and generated eta images, takes a blind test and drafts
a verdict; its answers are checked against the metrics. Results: `<run>/validation/` (`report.md`,
`summary.json`, `cases/`, `qwen/`); `--no-qwen` skips Qwen, `--qwen-only` reruns it on saved results.

`explore_agent.py` lets Qwen plan experiments on the surrogate: grids, points, refinement near the fitted
boundary, and `test_invariance` of parameter expressions. A point is a full parameter set: fixed parameters
(training medians, or `--base-case`, plus `--set NAME=VALUE`), the explored axes, and the parameters the case
generator derives from them (`interface_width_um`, `kappa`, `W`, `L1o`), recomputed as
`phase-field-model/generate_moose_simulation_files.py` does; derived parameters and `seed` cannot be explored. The
goal is checked at `--t-eval` (default: 25th percentile of the training cases' last times); onset times come
from `--times`. Results: `<run>/explore/<stamp>_<axes>/` (`report.md`, `phase.png`, `session.json`,
`moose_candidates.json`; with `--write-moose-inputs` also MOOSE `.i` files). Qwen's conclusions are drafts until
the MOOSE candidates are run.

## Parameter effect study

```bash
python effect_study.py --run runs/base --t-eval 10000
```

`effect_study.py` varies every independent parameter over its training range (derived parameters recomputed)
and measures the morphology of the generated eta images at `--t-eval`, with the same starting noise for every
point. Parts (`--parts`): `oat` one-at-a-time curves and an image montage; `ice` the same sweeps from several
base points (non-parallel curves = coupling); `pairs` maps over every pair with the interaction share H²;
`sobol` first-order and total Sobol indices with bootstrap intervals (ST − S1 = coupling); `time` metrics against
time; `data` the MOOSE cases next to the surrogate's curves. Output: `<run>/effect_study/<stamp>/report.md` with
all figures and tables, `summary.json`, `results.json` (`--plot-only` redraws). `--qwen` adds a drafted
interpretation whose cited keys are checked.
