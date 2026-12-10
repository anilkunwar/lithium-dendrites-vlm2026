#!/usr/bin/env python3
"""Prepare controlled interface-perturbation experiments and analyze numeric fields."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE = ROOT / 'phase-field-model' / 'template.i'


def positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one occurrence of {old!r} in template')
    return text.replace(old, new, 1)


def prepare(args):
    for value, name in [(args.amplitude_um, 'amplitude_um'), (args.sigma, 'sigma'),
                        (args.width_um, 'width_um'), (args.diffusivity, 'diffusivity'),
                        (args.reaction_rate, 'reaction_rate')]:
        positive(value, name)
    if not 4 <= args.width_um <= 10:
        raise ValueError('interface width must be 4-10 um for this fixed 1 um mesh; verify convergence')
    if not math.isfinite(args.potential) or args.potential > 0:
        raise ValueError('potential must be finite and non-positive')
    if args.modes < 1 or args.amplitude_um >= 10 or args.seed < 1:
        raise ValueError('modes and seed must be positive, and amplitude must be below 10 um')
    if not 0 <= args.noise < 1:
        raise ValueError('noise must be in [0,1)')
    template = Path(args.template).read_text()
    # These replacements and the geometry below deliberately target the repository template.
    if not all(s in template for s in ('nx = 200', 'ny = 200', 'xmax = 200', 'ymax = 200')):
        raise ValueError('This prototype requires the unmodified 200x200 um template mesh')
    delta = args.width_um * 1e-6
    kappa = 3 * args.sigma * delta / 2.2
    barrier = 13.2 * args.sigma / delta
    # Same reference mobility rule as the case generator, evaluated only once.
    l1 = args.reaction_rate * math.exp(.5 * 96485 * abs(args.potential) / 2494.2) * 1.875 / (.3 * barrier)
    if args.l1o is not None:
        positive(args.l1o, 'l1o'); l1 = args.l1o
    wave_um = 400 / args.modes
    if wave_um < 10:
        raise ValueError('Wavelength must be >=10 grid elements; use --modes <= 40')
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty; choose a fresh output directory')
    # Zero gradient of perturbation at the upper and lower boundaries.
    omega = args.modes * math.pi / 200
    # The true wavelength is 400/modes because cos(m*pi*y/L) has m half waves.
    wavelength = 400 / args.modes
    old = "expression = '0.5*(1-tanh((x-20)/(2e6*sqrt(kappa/(2*W)))))'"
    expr = f"expression = '0.5*(1-tanh((x-20-{args.amplitude_um:.12g}*cos({omega:.12g}*y))/(2e6*sqrt(kappa/(2*W)))))'"
    template = replace_once(template, old, expr)
    # Modify only the exact values, not the commented documentation.
    old_constants = "prop_values = '7.5e-13 1.0e-9 $L1o 1e-3 1e7 1.19'"
    template = replace_once(template, old_constants,
                            f"prop_values = '7.5e-13 {args.diffusivity:.12g} $L1o {args.reaction_rate:.12g} 1e7 1.19'")
    text = template
    values = {'POT_LEFT': args.potential, 'Noise': args.noise, 'SEED': args.seed,
              'kappa': kappa, 'W': barrier, 'L1o': l1, 'CASE': args.name}
    for key, value in values.items():
        text = text.replace('$'+key, str(value) if key in ('CASE','SEED') else f'{value:.12g}')
    if re.search(r'\$(?!\{fparse)', text):
        raise ValueError('Unresolved placeholder in generated input')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
        raise ValueError('name must contain only letters, digits, underscores or hyphens')
    record = {'case': args.name, 'modes': args.modes, 'wavelength_um': wavelength,
              'amplitude_um': args.amplitude_um, 'domain_y_um': 200., 'domain_x_um': 200.,
              'sigma_J_m2': args.sigma, 'interface_width_um': args.width_um,
              'Dl_m2_s': args.diffusivity, 'L2o_s-1': args.reaction_rate,
              'POT_LEFT_V': args.potential, 'Noise': args.noise, 'seed': args.seed,
              'kappa_J_m': kappa, 'W_J_m3': barrier, 'L1o_m3_J_s': l1,
              'mobility_policy': 'explicit' if args.l1o is not None else 'generator reference formula',
              'notes': ['Fixed-potential boundaries; no Sand-time equivalence is assumed.',
                        'c initial condition follows eta_ic via template function c_ic.',
                        'Check boundary conditions, mesh convergence, conservation and numerical validity before interpreting growth.']}
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{args.name}.i').write_text(text)
    (out / f'{args.name}.json').write_text(json.dumps(record, indent=2)+'\n')
    print(f'Wrote {out / (args.name + ".i")} and experiment metadata; no simulation was run.')
    print(f'Wave length = {wavelength:g} um; modes = {args.modes} half-waves; L1o = {l1:.6g}')


def time_files(path):
    result = []
    for f in Path(path).glob('*.npy'):
        try: t = float(f.stem)
        except ValueError: continue
        if math.isfinite(t): result.append((t, f))
    result.sort()
    if len(result) < 3 or len({t for t, _ in result}) != len(result):
        raise ValueError('At least three uniquely timed <time>.npy files are required')
    return result


def extract_front(eta, dx):
    if not np.isfinite(eta).all() or eta.ndim != 2 or eta.shape[1] < 2:
        raise ValueError('eta must be a finite 2D array')
    h, w = eta.shape
    fronts = np.empty(h)
    for y, row in enumerate(eta):
        if row[0] < .5:
            raise ValueError(f'row {y}: no electrode-connected eta>=0.5 at left boundary')
        liquid = np.flatnonzero(row < .5)
        if not len(liquid):
            raise ValueError(f'row {y}: interface has reached the right edge')
        j = int(liquid[0]); a, b = row[j-1], row[j]
        if np.any(row[j:] >= .5):
            raise ValueError(f'row {y}: multiple eta crossings; linear-mode analysis is not applicable')
        fronts[y] = (j-1 + (a-.5)/(a-b))*dx
    return fronts


def analyze(args):
    meta = json.loads(Path(args.meta).read_text())
    mode = int(meta['modes']); length_x = float(meta['domain_x_um']); length_y = float(meta['domain_y_um'])
    fs = time_files(args.npy_dir)
    if args.end is not None and args.start is not None and args.end <= args.start:
        raise ValueError('--end must be greater than --start')
    records = []
    for time, path in fs:
        if args.start is not None and time < args.start: continue
        if args.end is not None and time > args.end: continue
        arr = np.load(path, allow_pickle=False)
        if arr.ndim != 3 or arr.shape[2] < 1:
            raise ValueError(f'{path}: expected (H,W,C) with eta as channel 0')
        eta = arr[..., 0]; h, w = eta.shape
        front = extract_front(eta, length_x/(w-1))
        y = np.linspace(0, length_y, h)
        basis = np.cos(mode*np.pi*y/length_y)
        # Trapezoidal quadrature accounts for the included endpoints in the grid.
        amp = float(np.trapz((front-front.mean())*basis, y)*2/length_y)
        records.append({'time_ms': time, 'mean_front_um': float(np.trapz(front,y)/length_y),
                        'signed_amplitude_um': amp, 'amplitude_um': abs(amp),
                        'front_range_um': float(front.max()-front.min()), 'source': str(path)})
    if len(records) < 3:
        raise ValueError('At least three frames are needed in the selected fitting window')
    t = np.array([r['time_ms'] for r in records]); a = np.array([r['signed_amplitude_um'] for r in records])
    minimum = args.min_amplitude
    if np.any(np.abs(a) <= minimum) or np.any(a*a[0] <= 0):
        raise ValueError('Mode amplitude is too small or changes sign; choose another window or adjust --min-amplitude')
    loga = np.log(np.abs(a)); fit = np.polyfit(t, loga, 1); predicted = np.polyval(fit,t)
    resid = float(np.sum((loga-predicted)**2)); total = float(np.sum((loga-loga.mean())**2))
    result = {'case': meta['case'], 'modes': mode, 'wavelength_um': meta['wavelength_um'],
              'fit_start_ms': float(t[0]), 'fit_end_ms': float(t[-1]), 'frames': len(records),
              'growth_rate_per_ms': float(fit[0]), 'initial_fitted_amplitude_um': float(np.exp(fit[1]+fit[0]*t[0])),
              'log_amplitude_r2': float(1-resid/total) if total > 1e-24 else None,
              'max_abs_amplitude_um': float(np.abs(a).max()),
              'max_amplitude_to_wavelength': float(np.abs(a).max()/meta['wavelength_um']),
              'interpretation': 'descriptive exponential fit; verify linear regime, convergence, baseline drift and fit-window sensitivity',
              'limitations': ['No p-value or theory agreement is implied.', 'Discrete field interpolation and threshold affect measured amplitudes.',
                              'No causal claim or Sand-time prediction is implied.', 'Existing JPG images cannot recover absolute concentrations.']}
    out=Path(args.output)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'{out} is not empty')
    out.mkdir(parents=True, exist_ok=True)
    (out/'growth.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with (out/'front.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    axes[0].plot(t,a,'o-'); axes[0].set(xlabel='time (ms)',ylabel='signed mode amplitude (um)')
    axes[1].plot(t,loga,'o',label='measured'); axes[1].plot(t,predicted,label='linear fit')
    axes[1].set(xlabel='time (ms)',ylabel='log amplitude'); axes[1].legend()
    fig.savefig(out/'growth.png',dpi=150); plt.close(fig)
    print(json.dumps(result,indent=2))


def export(args):
    import sys
    path = Path(args.exodus)
    if not path.is_file() or path.suffix != '.e':
        raise ValueError('provide the main <case>.e Exodus file; materials files are not nodal fields')
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty')
    if args.grid_size < 2 or args.every < 1:
        raise ValueError('grid-size >= 2 and every >= 1 are required')
    sys.path.insert(0, str(ROOT / 'vision-language-model'))
    from step0_make_dataset_from_exodus import export_all_variables
    export_all_variables(str(path), str(out), variables=('eta','c','pot'),
                         sample_interval=args.every, grid_size=args.grid_size, save_images=False)
    files = list((out / 'npy_files').glob('*.npy'))
    if not files:
        raise RuntimeError('No arrays were exported; inspect converter output and Exodus variables')
    print(f'Exported {len(files)} numeric frames to {out / "npy_files"}')


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    g=sub.add_parser('prepare',help='write one MOOSE input and its metadata; does not run MOOSE')
    g.add_argument('--output',required=True); g.add_argument('--name',default='perturbation')
    g.add_argument('--template',default=str(DEFAULT_TEMPLATE)); g.add_argument('--modes',type=int,default=2,help='number of half-waves along the 200 um domain')
    g.add_argument('--amplitude-um',type=float,default=1.0); g.add_argument('--width-um',type=float,default=6.0)
    g.add_argument('--sigma',type=float,default=.45); g.add_argument('--potential',type=float,default=-.2)
    g.add_argument('--diffusivity',type=float,default=1e-9); g.add_argument('--reaction-rate',type=float,default=1e-3)
    g.add_argument('--l1o',type=float,help='fixed interface mobility for controlled comparisons')
    g.add_argument('--noise',type=float,default=0); g.add_argument('--seed',type=int,default=1);g.set_defaults(func=prepare)
    e=sub.add_parser('export',help='export eta/c/pot numerical arrays from a completed Exodus run')
    e.add_argument('--exodus',required=True); e.add_argument('--output',required=True); e.add_argument('--grid-size',type=int,default=201); e.add_argument('--every',type=int,default=1); e.set_defaults(func=export)
    a=sub.add_parser('analyze',help='fit perturbation amplitude from absolute eta npy arrays')
    a.add_argument('--npy-dir',required=True); a.add_argument('--meta',required=True); a.add_argument('--output',required=True)
    a.add_argument('--start',type=float); a.add_argument('--end',type=float); a.add_argument('--min-amplitude',type=float,default=.01); a.set_defaults(func=analyze)
    args=p.parse_args();args.func(args)


if __name__ == '__main__': main()
