# pf_reasoner

Qwen reads one phase-field case the way a scientist would: it watches the growth, proposes rival mechanisms,
measures the fields to test them, has its analysis reviewed, and is tested blind. Code decides every verdict on
the absolute npy fields; Qwen's text is a draft explanation.

Unlike `param_diffusion`, nothing is trained here: the input is the MOOSE result itself, either the npy fields
(`data/<case>/npy_files/<time>.npy` from `step0_make_dataset_from_exodus.py`, absolute values) or only the step0
JPGs (`--source jpg`; default when a case has no npy files). From the JPGs eta is decoded from the jet colors as in
step1; c and pot are only relative to each frame's color range, so probes then report orderings and ratios (e.g. the
field ratio tip / valley) and skip absolute checks (ion pile-up, current density). Images for Qwen are redrawn from
the arrays with a fixed color range and no margins, so a point Qwen names maps exactly onto the grid.

## Whole workflow (`pipeline.py`)

```bash
python pipeline.py --data ../data
python pipeline.py --data ../data --n-cases 6 --n-cf 2 --moose-dir ../../phase-field-model/MooseProject/generated_inputs
```

laws over all cases → choose `--n-cases` cases spread over the final classes and POT_LEFT (or `--cases`) →
`run_case.py` on each → counterfactual plans for `--n-cf` of them (MOOSE inputs only) → evaluation of every plan
whose runs are already converted in `--data`. Run the written inputs with MOOSE, convert them with step0 and rerun
the same command: finished steps are kept and the new runs are evaluated. `pipeline_report.md` (in
`<data>/summary/pf_pipeline/`) links every report and lists the MOOSE inputs still to run. `--steps` / `--redo`
choose steps; `--laws-args`, `--run-args`, `--cf-args` pass extra arguments.

## One case

```bash
python run_case.py --case ../data/case_001
python run_case.py --case ../data/case_001 --samples 3 --lang Chinese
python run_case.py --case ../data/case_001 --reason-model qwen3:32b --no-theorist-images --stages observe theorize critique
```

Rerunning with the same `--output` continues from the finished stages; `--overwrite` redoes them.

## Roles and the Qwen features they use

| stage | model | Qwen feature | what code checks |
|---|---|---|---|
| observe | `--vision-model` (Qwen3-VL instruct, no thinking) | several frames in one request in time order; grounding (points in 0..1000) | each event at its frame and point: tips near the point, tip count change, tip speed relative to the leading tip, detached deposit, step1 class, artefact flags (`observer.py`) |
| theorize | `--reason-model` (thinking build) | thinking; native tool calls to 13 probes; long context | at least two rival mechanisms per event; every hypothesis has a test (probe, key, comparison) that code runs: supported / refuted / untestable; `preregistered` = test stated before its number was seen; cited M ids exist (`theorist.py`) |
| self-consistency | same, `--samples K` | sampling several reasoning paths | share of samples whose supported mechanisms per event agree |
| critique | `--critic-model` (no thinking) | fast mode | review targets and citations exist; a `revise` with a high-severity issue triggers `--revise-rounds` theorist rounds (`critic.py`) |
| forecast | `--reason-model` | thinking with images | front at the next frame on 8 rows vs. the simulation, persistence and linear extrapolation (`blind_tests.py`) |
| hidden | `--reason-model` | thinking with images | from eta alone, the points of lowest c and strongest field: percentile of the true value near the interface vs. the "just ahead of the leading tip" baseline |

Ollama has no video input, so frames are sent as an ordered image list with their times in the text. The default
model names are examples; use the tags installed on your Ollama server. A text-only reasoning model needs
`--no-theorist-images` and cannot run `forecast` / `hidden`.

## Cross-case law distillation (`laws.py`, JPG-based)

```bash
python laws.py --data ../data
python laws.py --data ../data --no-qwen      # features, one-parameter baselines and the law book recheck only
```

From the eta JPGs of every case code measures onset time, front speed before onset, growth rate of the front
amplitude, finger spacing and the final morphology (`features.py`). The cases are split once into fit and held-out
cases. A Qwen thinking model sees the fit cases only (table summary, scatter of observables against parameters,
last frames ordered by POT_LEFT and Noise), calls `correlations` and `fit_law` (expression with coefficients
k1..k4, fitted by code with several starts, 5-fold CV), and submits laws with their physics. Code then scores every
law on the held-out cases against the best one-parameter law it finds itself: `accepted`, `weak` (no better than
that baseline) or `rejected`. Accepted laws go into `data/summary/laws/lawbook.json`, which is kept: each session
first refits every law of the book on the current data and appends whether it still holds. Counterfactual runs that
change the initial surface or the noise field are left out.

## Counterfactual experiments (`counterfactual.py`, JPG-based)

```bash
python counterfactual.py propose --case ../data/case_012 --n 3 --lawbook ../data/summary/laws/lawbook.json
# run the written case_012_cfNN.i with MOOSE, convert with step0, then
python counterfactual.py evaluate --plan ../data/case_012/pf_reasoner/counterfactual/<stamp>/plan.json --data ../data
```

`propose`: Qwen looks at the case (eta frames from JPGs, tips marked by code), may measure with the probes, and
designs experiments that separate a hypothesis about this case from a rival: `seed_bumps` (bumps or grooves on
the initial electrode), `new_noise_seed`, `param_change` (one sampled parameter; kappa, W, L1o recomputed as the
generator does) or `quiet_noise_strip` (noise off in a strip; uses ParsedMaterial `extra_symbols`, check your MOOSE
version). Both sides state their outcome at a comparison time before anything runs (at least one must contradict
the other); code checks the ranges and writes `<case>_cfNN.i` / `.json` (`--moose-dir` also writes them to
`generated_inputs/`) and `plan.json` with a hash of the predictions. Nothing is run. The case must come from the
current generator (params.json with sigma, width_elements and seed).

`evaluate`: code measures the original and each counterfactual at the comparison time and checks every
prediction: hypothesis supported, rival supported, both fit (not separated) or neither. Qwen (vision) may then draft
what was learned from the side-by-side images and the code checks (`--no-qwen` skips it). Output:
`evaluation.md`, `evaluation.json`, `X*_<case>.png`.

## Ollama robustness (`qwen_client.py`)

- Every script first checks that its models are installed (`ollama list`) and stops with a clear message if not.
- Sampling follows Qwen's recommendations instead of greedy decoding, which looped until the output limit
  (instruct: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5; thinking: temperature 0.6, top_p 0.95,
  top_k 20). `--temperature` / `--reason-temperature` change them; `--samples K` uses seeds 0..K-1.
- All text fields have length limits in the schemas. Answers are clipped to the schema before validation, and the
  clips are logged in `transcript.jsonl` (`clipped`, `parse_error`). The observer keeps the valid events of an answer
  and renumbers them. A cut-off (`done_reason` "length") or invalid answer is retried once with the error.
- HTTP 5xx and timeouts are retried (`--retries`). Before switching models, the others are unloaded so two large
  models do not share the GPU (`--no-unload` keeps them; `--keep-alive` sets how long a model stays loaded).
- Tool loops keep their context bounded (default `--num-ctx 65536`): each tool result enters the history cut to
  1500 characters (the full result stays in `probes.json` under its M id); above 70 % of the context older results
  are shortened, above 85 % only the submit tool is offered; on a context overflow the history is compressed and
  the turn retried once. Ollama's error text is printed when a request is rejected.
- The theorist must give rival hypotheses only for the `--max-events` (default 6) most reliable events (verified
  first, then by confidence); the others are listed as not analysed. A malformed tool call (Ollama HTTP 500) is
  asked again with a new seed; retries never reuse the failing seed. With a third of the turns left the model is told
  to submit (with the open problems), in the last three turns only the submit tool is offered, and a session without
  an answer reports why (turns used, probe calls, last problem).
- Event points at the image center (a common default instead of a located feature) are counted in the report.

## Probes (`probes.py`)

All on the npy fields (um, ms, c / c_0, V, V/m, A/m^2); every call gets an id M.. and is saved in `probes.json`.

- geometry: `front_metrics` (step1 metrics and class), `tips` (local maxima of the front, prominence
  `--tip-prominence`, radius by parabola fit), `front_spectrum`, `tip_track`, `growth_rate`
- fields: `tip_environment` (c, depletion, field and current density `--ahead-um` ahead of a tip vs. the nearest
  valley), `line_profile`, `region_stats`, `point_value`
- theory references: `sand_time`, `mullins_sekerka`, `dimensionless` (BV / Allen-Cahn rate ratio, F|pot|/RT,
  domain / diffusion length). These are order-of-magnitude estimates and say what they ignore.
- `artifact_check`: c range, c inside the metal, ion pile-up area, diffuse interface, eta range, detached deposit.
  An unphysical feature should be explained as `numerical_artifact`, not as physics.

## Output (`--output`, default `<case>/pf_reasoner/<stamp>/`)

`report.md` (artefact table, events with `overlay.png`, hypothesis ledger, per-event standing, review, blind tests
with `forecast.png`), `events.json`, `theory_s*.json` (answer, ledger, thinking), `critique*.json`, `blind.json`,
`probes.json`, `transcript.jsonl` (every Qwen exchange, including thinking), `run.json`.

## Limits

- `run_case.py` reads one case at a time; cross-case laws are in `laws.py`.
- The domain size comes from the mesh of `--template` (200 x 200 um); pass `--domain-um` for cases run with a
  different mesh, otherwise all lengths are scaled wrongly.
- Parameters missing from older `params.json` files (e.g. `sigma`, `W`) make some theory probes return an error
  rather than a guess.
- Thinking text is kept for inspection and is not evidence.
