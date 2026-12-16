#!/usr/bin/env python3
"""Describe transitional-frame errors on a saved validation set only."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();src=Path(a.validation);out=Path(a.output)
    if out.exists() and any(out.iterdir()):p.error('output directory is not empty')
    frames=[]
    for path in sorted((src/'cases').glob('*.json')):
        d=json.loads(path.read_text())
        if d.get('role')!='val': raise ValueError(f'{path}: expected validation role')
        n=len(d['times'])
        for i in range(n):
            if d['gt_classes'][i]!='transitional': continue
            reference=d['metrics']; pred=d['majority_classes'][i]
            frames.append({'case':d['case'],'time_ms':float(d['times'][i]),'predicted_class':pred,
                           'reference_amplitude':float(reference['amplitude']['gt'][i]),
                           'reference_length_ratio':float(reference['length_ratio']['gt'][i]),
                           'predicted_amplitude_mean':float(reference['amplitude']['mean'][i]),
                           'front_abs_error':float(reference['front_mean']['abs_err'][i]),
                           'amplitude_abs_error':float(reference['amplitude']['abs_err'][i]),
                           'correct':int(pred=='transitional')})
    if not frames: raise ValueError('No transitional validation frames found; check thresholds and validation paths')
    def describe(rs):
        return {'frames':len(rs),'cases':len({r['case'] for r in rs}),
                'median_reference_amplitude':float(np.median([r['reference_amplitude'] for r in rs])),
                'median_reference_length_ratio':float(np.median([r['reference_length_ratio'] for r in rs])),
                'median_front_abs_error':float(np.median([r['front_abs_error'] for r in rs])),
                'median_amplitude_abs_error':float(np.median([r['amplitude_abs_error'] for r in rs]))}
    bypred={k:describe([r for r in frames if r['predicted_class']==k]) for k in sorted({r['predicted_class'] for r in frames})}
    report={'cases':len({r['case'] for r in frames}),'frames':len(frames),
            'prediction_counts':dict(Counter(r['predicted_class'] for r in frames)),
            'by_prediction':bypred,'notes':['Validation frames, not independent samples; a case can contribute multiple frames.',
            'The transitional label depends on reference shape thresholds and per-frame JPG scaling.',
            'These summaries describe errors, not their cause; no test set used.']}
    out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (out/'transitional_frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=frames[0].keys());w.writeheader();w.writerows(frames)
    print(json.dumps(report,indent=2)); print('Saved:',out)


if __name__=='__main__':main()
