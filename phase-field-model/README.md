# MOOSE phase-field simulations

The generator creates randomized input files from `template.i` and writes the sampled and derived parameters alongside them. Run commands in this section from `phase-field-model/`.

## Generate cases

```bash
python generate_moose_simulation_files.py
```

The script currently generates 1,000 cases with random seed 2025 under `MooseProject/generated_inputs/`. Each case has a `.i` input file and a `.json` parameter record. Edit `NUM_CASES`, `SEED`, or `PARAM_RANGES` in the script to change the experiment. The sampled quantities are applied potential, reaction-rate noise, interfacial energy, and interface width; the generator calculates interface parameters and a random-field seed. Values written to `.i` are rounded, whereas the JSON stores sampled values.

**Existing files with the same case names are overwritten.** Preserve previous inputs before regenerating if they are needed to interpret existing results.

## Run simulations

Build a MOOSE application containing the custom source and headers in `MooseProject/src/` and `MooseProject/include/`. Configure the executable and environment for your installation, then run the batch script from `MooseProject/`:

```bash
cd MooseProject
MOOSE_EXEC=/absolute/path/to/your-app-opt NPROC_PER_JOB=8 MAX_PARALLEL=2 bash batch.sh
```

The script discovers `generated_inputs/case_*.i`, assigns physical cores, and writes logs to `logs/` and a run summary to `run_summary.csv`. The template writes results under `results/<case>/`. Its MPI mode activates the `moose` conda environment by default; set `CONDA_ENV` if needed. `INPUT_DIR`, `LOG_DIR`, `RESULTS_DIR`, `SUMMARY_CSV`, and `RESERVED_CORES` are also configurable environment variables. The template's output paths must remain consistent with the chosen working directory and summary settings.

Inspect the run summary and logs and filter unsuccessful or physically unreasonable cases before analysis. See [the analysis README](../vision-language-model/README.md) for conversion of Exodus results.
