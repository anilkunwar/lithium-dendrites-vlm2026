#!/usr/bin/env python3
"""Compare two forward surrogates on matching validation cases, times and shape classes."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def load(path):
    p=Path(path); result={}
    for case in sorted((p/'cases').glob('*.json')):
        d=json.loads(case.read_text())
        if d.get('role')!='val':raise ValueError(f'{case} is not validation data')
        for i,t in enumerate(d['times']):
            key=(d['case'],float(t))
            if key in result:raise ValueError(f'duplicate case/time {key}')
            result[key]={'gt_class':d['gt_classes'][i], 'pred_class':d['majority_classes'][i],
                         'front_err':float(d['metrics']['front_mean']['abs_err'][i]),
                         'amplitude_err':float(d['metrics']['amplitude']['abs_err'][i])}
    if not result:raise ValueError(f'no per-case validation JSON found under {p}')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True,help='baseline validation directory')
    p.add_argument('--candidate',required=True,help='candidate validation directory')
    p.add_argument('--output',required=True);p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();out=Path(a.output)
    if a.bootstrap<0:p.error('bootstrap must be non-negative')
    if out.exists() and any(out.iterdir()):p.error('output directory is not empty')
    left=load(a.baseline);right=load(a.candidate)
    if left.keys()!=right.keys():
        raise ValueError(f'Validation case/time sets differ: only baseline {len(left.keys()-right.keys())}, only candidate {len(right.keys()-left.keys())}; use the same split and sampled times')
    rows=[]
    for (case,t),b in sorted(left.items()):
        c=right[(case,t)]
        if b['gt_class']!=c['gt_class']:raise ValueError(f'reference class differs for {case} at {t}; check data, resolution and thresholds')
        rows.append({'case':case,'time_ms':t,'reference_class':b['gt_class'],
                     'baseline_front_abs_error':b['front_err'],'candidate_front_abs_error':c['front_err'],
                     'baseline_amp_abs_error':b['amplitude_err'],'candidate_amp_abs_error':c['amplitude_err'],
                     'baseline_correct':int(b['gt_class']==b['pred_class']), 'candidate_correct':int(c['gt_class']==c['pred_class'])})
    rng=np.random.default_rng(a.seed);summary={}
    for label in ('uniform','transitional','dendritic','none'):
        group=[r for r in rows if r['reference_class']==label]; cases=sorted({r['case'] for r in group})
        metrics={}
        for name,base,cand in [('front_abs_error','baseline_front_abs_error','candidate_front_abs_error'),('amplitude_abs_error','baseline_amp_abs_error','candidate_amp_abs_error'),('class_accuracy','baseline_correct','candidate_correct')]:
            vals=np.array([[np.mean([r[base] for r in group if r['case']==case]), np.mean([r[cand] for r in group if r['case']==case])] for case in cases])
            if not len(vals): metrics[name]=None;continue
            diff=vals[:,1]-vals[:,0];ci=None
            if len(vals)>=2 and a.bootstrap>=20:
                draws=np.array([rng.choice(diff,len(diff),replace=True).mean() for _ in range(a.bootstrap)])
                ci=[float(x) for x in np.quantile(draws,[.025,.975])]
            metrics[name]={'baseline_case_mean':float(vals[:,0].mean()),'candidate_case_mean':float(vals[:,1].mean()),
                           'candidate_minus_baseline':float(diff.mean()),'case_bootstrap_95pct':ci}
        summary[label]={'cases':len(cases),'frames':len(group),'metrics':metrics}
    out.mkdir(parents=True,exist_ok=True)
    report={'baseline':a.baseline,'candidate':a.candidate,'matched_frames':len(rows),'groups':summary,
            'notes':['Validation only; equal case weights within each class; paired differences candidate minus baseline.',
                     'Confidence intervals resample cases and assume independence; repeated hyperparameter selection can bias validation results.',
                     'Lower errors are better; higher class accuracy is better.',
                     'Independent final assessment needs a new untouched grouped test set.']}
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (out/'paired_frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(json.dumps(report,indent=2));print('Saved:',out)


if __name__=='__main__':main()
