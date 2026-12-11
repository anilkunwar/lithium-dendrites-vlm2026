#!/usr/bin/env python3
"""Stratify saved forward-surrogate test errors and identify exploratory voltage pairs."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import step1_classify_morphology as morphology


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        else: f.write('')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--max-other-range',type=float,default=.1,help='max normalized gap per other independent parameter')
    p.add_argument('--min-voltage-range',type=float,default=.2,help='minimum voltage separation, fraction of observed training range')
    p.add_argument('--time-tolerance-ms',type=float,help='max difference in selected MOOSE times (default 5%% of t_eval)')
    p.add_argument('--max-pairs',type=int,default=200)
    p.add_argument('--voltage-only',action='store_true',help='skip test-set stratification entirely')
    a=p.parse_args();root=Path(a.run);data=Path(a.data);out=Path(a.output)
    if out.exists() and any(out.iterdir()):p.error('output directory is not empty')
    if not 0<=a.max_other_range<=1 or not 0<a.min_voltage_range<=1 or a.max_pairs<1 or (a.time_tolerance_ms is not None and a.time_tolerance_ms<0):p.error('invalid pair controls')
    if a.voltage_only: samples=[]
    else:
        with (root/'workflow'/'test'/'per_sample.csv').open() as f: samples=list(csv.DictReader(f))
    cfg=json.loads((root/'config.json').read_text());split=json.loads((root/'split.json').read_text())
    result=json.loads((root/'workflow'/'parameter_effects'/'results.json').read_text())
    effect=json.loads((root/'workflow'/'parameter_effects'/'summary.json').read_text())
    lut=morphology.jet_lookup(); limits=SimpleNamespace(uniform_amp=.03,uniform_len=1.1,dendrite_amp=.10,dendrite_len=1.5)
    frames={}
    for r in samples:
        case=r['case'];t=float(r['time']); key=(case,t)
        if case not in split.get('test',{}):raise ValueError(f'{case} in sample output is not in test split')
        frames.setdefault(key,[]).append(r)
    frame_rows=[]; skipped=[]
    for (case,t), rows in sorted(frames.items()):
        image=data/case/'image_files'/'eta'/f'eta_t{t:.6f}.jpg'
        if not image.exists():
            candidates = []
            for path in (data/case/'image_files'/'eta').glob('eta_t*.jpg'):
                try:
                    if abs(float(path.stem[5:])-t) <= 1e-6 * max(1.,abs(t)): candidates.append(path)
                except ValueError:
                    continue
            if len(candidates) != 1:
                skipped.append({'case':case,'time_ms':t,'reason':f'expected one matching reference image, found {len(candidates)}'});continue
            image = candidates[0]
        eta,bad=morphology.decode(str(image),lut,int(cfg['size']))
        m=morphology.front_metrics(eta,.5)
        label=morphology.classify(m,limits) if m else 'none'
        row={'case':case,'time_ms':t,'reference_class':label,'reference_amplitude':m['amplitude'] if m else None,
             'off_colormap_fraction':bad,'samples':len(rows)}
        for metric in ('eta_iou','front_err','rmse_eta'):
            row[metric]=float(np.mean([float(r[metric]) for r in rows]))
        frame_rows.append(row)
    groups={}
    for label in ('uniform','transitional','dendritic','none'):
        sub=[r for r in frame_rows if r['reference_class']==label]; cases=sorted({r['case'] for r in sub})
        averages={}
        if cases:
            for metric in ('eta_iou','front_err','rmse_eta'):
                averages[metric]=float(np.mean([np.mean([r[metric] for r in sub if r['case']==c]) for c in cases]))
        groups[label]={'frames':len(sub),'cases':len(cases),'case_balanced_mean':averages or None}
    # Use train+val observed cases only; no test cases in exploratory matching.
    observed=[r for r in result.get('data',{}).get('rows',[]) if r.get('role') in ('train','val') and r.get('case') not in split.get('test',{})]
    nominal=effect.get('setup',{}).get('t_eval');tol=a.time_tolerance_ms if a.time_tolerance_ms is not None else abs(float(nominal or 0))*.05
    params={}
    for r in observed:
        name=r['case']; path=data/name/'params.json'
        if not path.exists():continue
        d=json.loads(path.read_text());params[name]={k:float(v) for k,v in d.items() if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)}
    independent=['Noise','sigma','width_elements']
    used=[k for k in independent if params and all(k in v for v in params.values())]
    ranges={k:max(v[k] for v in params.values())-min(v[k] for v in params.values()) for k in used} if params else {}
    ranges={k:v for k,v in ranges.items() if v>0}
    vr=max((v.get('POT_LEFT',-math.inf) for v in params.values()),default=0)-min((v.get('POT_LEFT',math.inf) for v in params.values()),default=0)
    pairs=[]
    if vr>0 and ranges:
        for i,left in enumerate(observed):
            a1=params.get(left['case'],{})
            for right in observed[i+1:]:
                b=params.get(right['case'],{})
                if 'POT_LEFT' not in a1 or 'POT_LEFT' not in b or any(k not in a1 or k not in b for k in ranges):continue
                if abs(a1['POT_LEFT']-b['POT_LEFT']) < a.min_voltage_range*vr or abs(left['time']-right['time'])>tol:continue
                if nominal is not None and (abs(left['time']-nominal)>tol or abs(right['time']-nominal)>tol):continue
                gaps={k:abs(a1[k]-b[k])/r for k,r in ranges.items()}
                if max(gaps.values())>a.max_other_range:continue
                low,high=(left,right) if a1['POT_LEFT']<b['POT_LEFT'] else (right,left)
                lp,hp=params[low['case']],params[high['case']]
                pairs.append({'more_negative_case':low['case'],'less_negative_case':high['case'],
                              'more_negative_voltage':lp['POT_LEFT'],'less_negative_voltage':hp['POT_LEFT'],
                              'time_more_negative_ms':low['time'],'time_less_negative_ms':high['time'],
                              'max_other_normalized_gap':max(gaps.values()),
                              'front_mean_difference':low['front_mean']-high['front_mean'],
                              'amplitude_difference':low['amplitude']-high['amplitude'],
                              'nonuniform_difference':low['p_nonuniform']-high['p_nonuniform'],
                              **{f'{k}_normalized_gap':v for k,v in gaps.items()}})
    pairs.sort(key=lambda r:(r['max_other_normalized_gap'],abs(r['time_more_negative_ms']-r['time_less_negative_ms'])))
    total_pairs=len(pairs)
    pair_summary = {}
    if pairs:
        for key in ('front_mean_difference', 'amplitude_difference', 'nonuniform_difference'):
            vals = np.array([row[key] for row in pairs])
            pair_summary[key] = {'median': float(np.median(vals)), 'fraction_positive': float(np.mean(vals > 0)),
                                 'fraction_zero': float(np.mean(vals == 0))}
    unique_cases = len({r[k] for r in pairs for k in ('more_negative_case', 'less_negative_case')})
    pairs=pairs[:a.max_pairs]
    scan=result.get('oat',{}).get('POT_LEFT')
    report={'test_frames_analyzed':len(frame_rows),'test_cases':len({r['case'] for r in frame_rows}),'missing_reference_frames':len(skipped),
            'test_by_reference_class':groups,'effect_scan_voltage':scan,
            'existing_voltage_pairs':{'candidate_cases':len(observed),'total_matching_pairs':total_pairs,'pairs_written':len(pairs),
                'distinct_cases_in_all_pairs':unique_cases,'all_pairs_descriptive':pair_summary,
                'other_parameters_checked':sorted(ranges),'missing_parameter_names':[k for k in independent if k not in ranges],
                'max_other_normalized_gap':a.max_other_range,'min_voltage_range_fraction':a.min_voltage_range,'time_tolerance_ms':tol,
                'derived_parameters_not_independently_controlled':['L1o','kappa','W'],
                'note':'Each case and pair must be within time tolerance of the target and each other; overlapping non-independent pairs do not establish causal effects. No test cases were used.'},
            'limitations':['Class from separately decoded reference eta JPG; thresholds and per-frame scaling affect categories.',
                'Cases may appear in multiple morphology groups; case-balanced averages use only eligible frames.',
                'Voltage pair matching does not account for random field seeds, all possible confounders or causal identification.',
                'Rows use nearest existing times from effect study and can differ between cases; inspect times.',
                'POT_LEFT and derived mobility can vary together; see generator and actual MOOSE inputs.',
                'JPG fields do not provide absolute physical concentrations; independent time frames are not trajectories.']}
    out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (out/'skipped.json').write_text(json.dumps(skipped,indent=2)+'\n')
    write_csv(out/'test_frames_by_morphology.csv',frame_rows);write_csv(out/'voltage_candidate_pairs.csv',pairs)
    print(json.dumps({k:v for k,v in report.items() if k != 'effect_scan_voltage'},indent=2))
    print('Saved results:',out)


if __name__=='__main__':main()
