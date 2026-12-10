#!/usr/bin/env python3
"""Analyze tip-neighborhood versus far-field accuracy in saved Q-EFI predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, signal


def metric(mask, reference, prediction, lower, upper):
    if not mask.any():
        return None
    delta = prediction[mask] - reference[mask]
    return {'pixels': int(mask.sum()), 'mae': float(np.abs(delta).mean()),
            'bias': float(delta.mean()), 'rmse': float(np.sqrt(np.mean(delta**2))),
            'coverage_90': float(((reference[mask] >= lower[mask]) & (reference[mask] <= upper[mask])).mean()),
            'width_90': float((upper[mask] - lower[mask]).mean())}


def analyze(path, args):
    with np.load(path, allow_pickle=False) as d:
        fields = {k: np.asarray(d[k], dtype=np.float64) for k in ('eta', 'truth', 'mean', 'lower', 'upper')}
        source = str(d['target_source']) if 'target_source' in d else 'unknown'
        time = float(d['time'])
    eta, truth, pred, low, high = (fields[k] for k in ('eta', 'truth', 'mean', 'lower', 'upper'))
    if eta.ndim != 2 or any(a.shape != eta.shape or not np.isfinite(a).all() for a in fields.values()):
        raise ValueError(f'{path}: expected same-shaped, finite 2D fields')
    if np.any(low > high):
        raise ValueError(f'{path}: lower interval exceeds upper interval')
    h, w = eta.shape
    metal = eta >= args.threshold
    labels, _ = ndimage.label(metal)
    attached = np.unique(labels[:, 0]); attached = attached[attached != 0]
    surface = np.isin(labels, attached) if len(attached) else np.zeros_like(metal)
    valid = surface.any(axis=1)
    if not valid.all():
        return None, [], {'file': str(path), 'reason': 'attached deposit absent in one or more rows'}
    front = w - 1 - np.argmax(surface[:, ::-1], axis=1)
    smooth = ndimage.gaussian_filter1d(front.astype(float), sigma=args.smooth) if args.smooth else front.astype(float)
    peaks, props = signal.find_peaks(smooth, prominence=args.prominence, distance=args.min_spacing)
    yy, xx = np.indices((h, w)); electrolyte = ~metal
    far = electrolyte & (xx >= front[:, None] + args.far_distance)
    near_union = np.zeros_like(metal)
    tips = []
    case = path.parent.name
    for k, y in enumerate(peaks):
        x = int(front[y])
        # The ROI is a local box ahead of this tip, intersected with the liquid.
        region = electrolyte & (np.abs(yy-y) <= args.tip_radius) & (xx > x) & (xx <= x + args.tip_ahead)
        near_union |= region
        if not region.any():
            continue
        coords = np.argwhere(region)
        rt = coords[int(np.argmax(truth[region]))]; rp = coords[int(np.argmax(pred[region]))]
        tip = {'case': case, 'file': str(path), 'time': time, 'tip_y': int(y), 'tip_x': x,
               'prominence_pixels': float(props['prominences'][k]), 'roi_pixels': int(region.sum()),
               'reference_peak_y': int(rt[0]), 'reference_peak_x': int(rt[1]),
               'generated_peak_y': int(rp[0]), 'generated_peak_x': int(rp[1]),
               'reference_peak': float(truth[tuple(rt)]), 'generated_peak': float(pred[tuple(rp)]),
               'peak_position_error_pixels': float(np.linalg.norm(rt-rp)),
               'peak_intensity_error': float(pred[tuple(rp)]-truth[tuple(rt)]),
               'reference_point_error': float(pred[tuple(rt)]-truth[tuple(rt)])}
        tip.update({f'roi_{key}': value for key, value in metric(region, truth, pred, low, high).items()})
        tips.append(tip)
    row = {'case': case, 'file': str(path), 'time': time, 'target_source': source,
           'tip_count_detected': int(len(peaks)), 'tip_count_usable': len(tips),
           'front_amplitude_pixels': float(np.percentile(front, 95)-np.percentile(front, 5)),
           'tip_region': metric(near_union, truth, pred, low, high),
           'far_region': metric(far, truth, pred, low, high)}
    return row, tips, None


def average_by_case(rows, group, keys):
    case_ids = sorted({r['case'] for r in rows if r.get(group) is not None})
    bycase = {}
    for case in case_ids:
        values = [r[group] for r in rows if r['case'] == case and r.get(group) is not None]
        bycase[case] = {key: float(np.mean([v[key] for v in values])) for key in keys}
    mean = {key: float(np.mean([v[key] for v in bycase.values()])) for key in keys} if bycase else None
    return {'eligible_cases': len(bycase), 'case_balanced_mean': mean, 'per_case': bycase}


def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', required=True, help='evaluate output containing CASE/*.npz')
    p.add_argument('--output', required=True, help='new analysis output directory')
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--prominence', type=float, default=2., help='tip prominence in image-grid pixels')
    p.add_argument('--min-spacing', type=int, default=5, help='minimum peak spacing in rows')
    p.add_argument('--smooth', type=float, default=1., help='Gaussian smoothing sigma in rows')
    p.add_argument('--tip-radius', type=int, default=3, help='ROI half-height in rows')
    p.add_argument('--tip-ahead', type=int, default=6, help='ROI distance in columns ahead of tip')
    p.add_argument('--far-distance', type=int, default=10, help='minimum distance in columns ahead of row front')
    args = p.parse_args()
    if not 0 < args.threshold < 1 or args.prominence <= 0 or args.min_spacing < 1 or args.smooth < 0 or args.tip_radius < 0 or args.tip_ahead < 1 or args.far_distance < 1:
        p.error('invalid threshold, prominence, smoothing, distance or ROI size')
    root = Path(args.results); paths = sorted(root.glob('*/[0-9]*.npz'))
    if not paths:
        p.error(f'No CASE/<frame>.npz files found in {root}')
    out = Path(args.output)
    if any((out/name).exists() for name in ('summary.json','frames.csv','tips.csv','skipped.json')):
        p.error(f'{out} already has analysis results; choose a different --output')
    rows, tips, skipped = [], [], []
    for i, path in enumerate(paths):
        row, tip_rows, skipped_row = analyze(path, args)
        if row: rows.append(row)
        if skipped_row: skipped.append(skipped_row)
        tips.extend(tip_rows)
        if (i+1) % 500 == 0: print(f'Processed {i+1}/{len(paths)} frames', flush=True)
    if not rows:
        raise ValueError('No valid frames: no attached deposit spanning all rows')
    sources = sorted({r['target_source'] for r in rows})
    if len(sources) != 1:
        raise ValueError(f'Mixed target sources in results: {sources}')
    metrics = ('mae','bias','rmse','coverage_90','width_90')
    tips_by_file = {}
    for tip in tips:
        tips_by_file.setdefault(tip['file'], []).append(tip)
    for row in rows:
        tt = tips_by_file.get(row['file'], [])
        row['peak_metrics'] = ({k: float(np.mean([t[k] for t in tt])) for k in ('peak_position_error_pixels','peak_intensity_error','reference_point_error')} if tt else None)
    summary = {'target_source': sources[0], 'configuration': vars(args), 'frames_total': len(paths),
               'frames_analyzed': len(rows), 'frames_with_tip': sum(r['tip_count_usable']>0 for r in rows),
               'usable_tips': len(tips), 'skipped_frames': len(skipped),
               'tip_region': average_by_case(rows, 'tip_region', metrics),
               'far_region': average_by_case(rows, 'far_region', metrics),
               'peak_metrics': average_by_case(rows, 'peak_metrics', ('peak_position_error_pixels','peak_intensity_error','reference_point_error')),
               'notes': ['Cases are equally weighted after averaging frames within each case; each frame weights eligible tips equally for peak metrics.',
                         'Far and tip regions are independent and may overlap; distances are grid pixels, not physical units.',
                         'Peak search is the maximum in the ROI, not proof of a physical peak; ties and flat fields can make locations unstable.',
                         'JPG targets and eta masks are approximate per-frame relative jet values; no absolute concentration or calibration is implied.']}
    out.mkdir(parents=True, exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    (out/'skipped.json').write_text(json.dumps(skipped, indent=2)+'\n')
    flat = []
    for row in rows:
        r = {k:v for k,v in row.items() if k not in ('tip_region','far_region','peak_metrics')}
        for region in ('tip_region','far_region'):
            for k in ('pixels',)+metrics: r[region+'_'+k] = row[region][k] if row[region] else None
        flat.append(r)
    write_csv(out/'frames.csv', flat); write_csv(out/'tips.csv', tips)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('tip_region','far_region','peak_metrics','notes')}, indent=2))
    for group in ('tip_region','far_region','peak_metrics'):
        print(group, json.dumps({k:v for k,v in summary[group].items() if k != 'per_case'}))
    print(f'Results saved in {out}')


if __name__ == '__main__':
    main()
