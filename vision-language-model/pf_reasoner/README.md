# pf_reasoner

Qwen reads one phase-field case the way a scientist would: it watches the growth, proposes rival mechanisms,
measures the fields to test them, has its analysis reviewed, and is tested blind. Code decides every verdict on
the absolute npy fields; Qwen's text is a draft explanation.

Unlike `param_diffusion`, nothing is trained here: the input is the MOOSE result itself
(`data/<case>/npy_files/<time>.npy` and `params.json` from `step0_make_dataset_from_exodus.py`). Images for Qwen
are drawn from the npy arrays with a fixed color range and no margins, so a point Qwen names maps exactly onto the
grid.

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

- One case at a time; scaling laws across cases need more cases.
- The domain size comes from the mesh of `--template` (200 x 200 um); pass `--domain-um` for cases run with a
  different mesh, otherwise all lengths are scaled wrongly.
- Parameters missing from older `params.json` files (e.g. `sigma`, `W`) make some theory probes return an error
  rather than a guess.
- Thinking text is kept for inspection and is not evidence.
