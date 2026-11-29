# Vision-language analysis of lithium dendrite growth

This project generates lithium electrodeposition simulations with MOOSE, converts the results into time-series datasets, and analyzes growth morphology. It also contains a conditional diffusion model for generating field images from simulation parameters and time.

## Workflow

1. Generate randomized MOOSE cases from `phase-field-model/template.i`.
2. Run the cases with the MOOSE application and save Exodus results.
3. Convert results to field images, arrays, and parameter records.
4. Classify morphology with numerical image measurements and optionally compare the results with a vision-language model through Ollama.
5. Optionally train and evaluate a conditional diffusion surrogate, then use it to explore parameter space.

See [phase-field-model/README.md](phase-field-model/README.md) for simulation setup, [vision-language-model/README.md](vision-language-model/README.md) for dataset preparation and analysis, and [param_diffusion/README.md](vision-language-model/param_diffusion/README.md) for surrogate training and validation.

Simulation outcomes and model-generated interpretations require scientific review. In particular, randomly sampled parameters can produce physically unreasonable or failed simulations.

## Contributors

Hao Tang, Nele Moelans, and Anil Kunwar.
