# Lithium deposition: single-mode interface stability

This independent first-stage workflow investigates whether a small, prescribed interface perturbation grows or decays in the repository's existing MOOSE model. It writes one controlled input at a time, exports numeric fields from a completed Exodus simulation and fits the specified spatial mode. It does **not** run a simulation automatically, establish causal mechanisms, calculate a theoretical dispersion relation, or validate the model against experiments.

## Start here: analyze existing JPG simulations

You do **not** need to run new simulations or have `.npy` files. This command uses existing `data/<case>/params.json` and `image_files/{eta,c,pot}/*_t<time>.jpg`, reusing the repository's `pf_reasoner` JPG decoder and geometry utilities:

```bash
python vision-language-model/deposition_mechanisms/analyze_existing.py \
  --data vision-language-model/data \
  --output vision-language-model/deposition_mechanisms/runs/existing_analysis
```

The script surveys 21 equally spaced candidate times between 10% and 90% of the common time span, chooses the candidate with the most paired eta/c/pot images within the tolerance, and uses at most one frame per case. The default tolerance is 10% of the common overlap. This is a coarse search, not a guarantee of globally maximal coverage. Coverage optimization may select an early or otherwise unrepresentative time; inspect actual sampled times and compare several explicit times. It skips and logs missing fields, missing timepoints and invalid geometry. To inspect coverage without running measurements, use `--survey-only` with a fresh output directory. For a meaningful common observation time, explicitly set `--time TIME_MS --tolerance TOLERANCE_MS`; skipped/censored cases may be systematically different. Run a small quick check with `--limit 20`. It uses a 200 x 200 µm domain unless `--domain-um X Y` is supplied. Inspect actual frame times and geometric assumptions before comparing results.

Outputs: `summary.json` (sample counts, matched tip/valley comparisons, exploratory case-level Spearman correlations and bootstrap intervals), `cases.csv` (one row per analyzed case with actual time and parameters), and `skipped.json`. Tip/valley comparisons are medians within each case; the concentration difference and potential-gradient ratio are compared only **within each same frame**. Gradient ratios with a nearly zero denominator and sample points outside electrolyte or near the boundary are excluded. Results are geometric/relative proxies, not absolute concentration, electric field, current, PDE component decomposition, or proof of a mechanism. The gradient-ratio denominator cutoff is a numerical threshold on the JPG-normalized field and results may be unstable near it. Results involving tip/valley pairs are conditional on finding usable tips and valleys and can have selection bias. `amplitude_change_um` is measured from the first available frame to the chosen frame; a field measured at that chosen frame is contemporaneous, not a prospective prediction. Randomized inputs and derived coupled parameters make associations noncausal; bootstrap intervals assume independent cases.

Optional: append `--qwen-model YOUR_INSTALLED_OLLAMA_MODEL` to request Chinese hypotheses based on the numeric summary, saving `qwen_unverified.md`. This call sends text only, not the JPGs, and its response is unverified. Ollama must be running; numeric output is saved even if the request fails. The exploratory correlations and proposed mechanisms require independent validation and theory matched to this potentiostatic model; the script does not claim to verify any theory.

For sensitivity repeat in new output directories with e.g. `--ahead-um 3` or `--ahead-um 8`, and `--prominence-um 2` or `--prominence-um 5`; inspect coverage and skipped cases as well as estimates. Existing failed or numerically unphysical runs should be filtered before analysis: this script does not verify simulation logs or mass balance.

## Optional future controlled study

## Physical scope

The existing template contains an eta interface, concentration, potential, Butler–Volmer reaction, ion diffusion/migration, and interface-energy terms. `Noise` scales a frozen random field in the reaction rate; it is not an explicit chemical SEI model. Inputs use the template's fixed 200 × 200 µm mesh (1 µm spacing), potentiostatic boundaries, normalized concentration, and ms time units. `sigma` and interface width determine kappa and W. The script replaces the initial interface with

`x(y) = 20 + A cos(m*pi*y/200)` in µm,

with `m` half-waves and wavelength `400/m` µm. The zero normal slope at y=0 and y=200 is compatible with the template's natural side boundaries. The existing concentration initial condition remains a function of `eta_ic`, so the concentration profile follows the perturbed interface. Initial relaxation may still occur; verify it and choose a suitable fitting window.

## 1. Prepare one input

Run from the repository root:

```bash
python vision-language-model/deposition_mechanisms/study.py prepare \
  --output vision-language-model/deposition_mechanisms/runs/mode2 \
  --name mode2 --modes 2 --amplitude-um 1 --noise 0
```

This produces `mode2.i` and `mode2.json`; it will not overwrite a nonempty directory. Examine both before running. The metadata records physical values, geometry, perturbation and mobility policy. `--help` lists controls for voltage, diffusion, reaction, surface energy, interface width and seed.

For fair parameter comparisons keep initial shape, seed, all other settings, and output times consistent. **By default L1o is computed from reaction rate, voltage, W and the generator's fixed ratio.** Thus independently preparing cases while changing those values also changes L1o. For a controlled sweep first note `L1o_m3_J_s` in the reference JSON, then pass the same `--l1o VALUE` to *every* comparison case. Similarly changing sigma or width changes kappa/W by construction. Treat changing parameters and numerical interface width as a modeling choice, not a pure independent intervention. The mode2 example is a starting point, not evidence that the perturbation is in a converged linear regime.

## 2. Run MOOSE and export

Use the already-built project executable and the project environment. From the repository root, an example is:

```bash
cd phase-field-model/MooseProject
/path/to/your-app-opt -i ../../vision-language-model/deposition_mechanisms/runs/mode2/mode2.i
cd ../..
```

The input inherits `results/mode2/` output paths and end/termination rules from the template. Ensure the results path does not already contain another run and review the solver log, stop reason, eta and concentration bounds, and `li_balance_error` before use. The tool does not validate whether MOOSE completed successfully. MOOSE installation/build and a functioning model are prerequisites.

Convert the **main** Exodus file, not `mode2_materials.e`, to numeric arrays using the existing converter (requires netCDF4, SciPy, NumPy and Matplotlib):

```bash
python vision-language-model/deposition_mechanisms/study.py export \
  --exodus phase-field-model/MooseProject/results/mode2/mode2.e \
  --output vision-language-model/deposition_mechanisms/runs/mode2_fields
```

This invokes the project's existing converter for eta, c, pot and saves `npy_files/<time>.npy` on a uniform grid (default 201 × 201); time is the model time in ms. The output must be empty. Exodus filenames, variable availability, mesh geometry and data units must match the converter assumptions. The converter and actual MOOSE execution have not been independently validated by this prototype.

## 3. Measure mode growth

```bash
python vision-language-model/deposition_mechanisms/study.py analyze \
  --npy-dir vision-language-model/deposition_mechanisms/runs/mode2_fields/npy_files \
  --meta vision-language-model/deposition_mechanisms/runs/mode2/mode2.json \
  --output vision-language-model/deposition_mechanisms/runs/mode2_analysis \
  --start 0 --end 100
```

Select `--start` and `--end` from actual output times and the early linear-looking regime; the example window is not a physics-derived choice. The tool interpolates the first eta=0.5 crossing from the left in each row, projects the resulting front onto the known cosine mode, and fits `log(|A|)` against time. It stops on multiple crossings, a missing interface, sign change or very small amplitude instead of silently assigning a growth rate. The output includes `growth.json` (rate in 1/ms and diagnostics), `front.csv`, and `growth.png`. At least three distinct frames in the selected window are required. The fitted slope is descriptive and is **not** proof of an eigenmode or a theoretical growth rate. Interpolation, mesh, finite-amplitude effects, startup transients and fitting-window choices can change it.

For a meaningful study compare multiple wavelengths and paired physical settings with fixed unrelated parameters; repeat at different mesh/interface width, perturbation amplitude, timestep and fit windows. Check mass balance and early transients. The present workflow does not automatically perform those convergence studies, fit uncertainty, calculate tip/valley concentration, flux or reaction rates, implement Sand's law, derive a dispersion relation, use Qwen, or establish that a predicted trend applies to real lithium deposition. Sand-time formulas for galvanostatic conditions should not be directly compared with these potentiostatic simulations.

## Audit data for a forward diffusion surrogate

Before using `../param_diffusion` as a forward surrogate, inventory the JPGs and parameter schemas without loading all images into RAM:

```bash
python vision-language-model/deposition_mechanisms/audit_surrogate_data.py \
  --data vision-language-model/data \
  --output vision-language-model/deposition_mechanisms/runs/forward_audit.json
```

The report includes cases with exactly matched eta/c/pot timestamps, parameter schemas and numeric ranges, time coverage and a lower-bound estimate of the float32 image storage in the existing eager-loading training pipeline. The actual peak RAM and GPU memory may be much larger. `--variables eta` estimates an eta-only run. The audit cannot detect related experiment families, validate physical results, reconcile rounded input values, or check JPG color-scale fidelity. Results on one case cannot test generalization to new parameters.

For the end-to-end train/validation/retraining/test/parameter-scan workflow, see [WORKFLOW_zh.md](WORKFLOW_zh.md).
