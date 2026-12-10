# Lithium deposition: single-mode interface stability

This independent first-stage workflow investigates whether a small, prescribed interface perturbation grows or decays in the repository's existing MOOSE model. It writes one controlled input at a time, exports numeric fields from a completed Exodus simulation and fits the specified spatial mode. It does **not** run a simulation automatically, establish causal mechanisms, calculate a theoretical dispersion relation, or validate the model against experiments.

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
