#!/usr/bin/env python3
"""Run voltage sweeps at several observed training conditions and early times."""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
import numpy as np

EFFECT=Path(__file__).resolve().parents[1]/'param_diffusion'/'effect_study.py'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--base-cases',nargs='+',help='explicit training case names; default uses low/median/high training Noise')
    p.add_argument('--times',type=float,nargs='+',help='model times in ms; default 10th and 25th percentile of training end times')
    p.add_argument('--samples',type=int,default=16);p.add_argument('--points',type=int,default=21);p.add_argument('--steps',type=int,default=50)
    p.add_argument('--dry-run',action='store_true',help='print plan without creating output')
    a=p.parse_args();run=Path(a.run).resolve();data=Path(a.data).resolve();out=Path(a.output).resolve()
    if min(a.samples,a.steps)<1 or a.points<2:p.error('samples and steps must be positive, points >= 2')
    split=json.loads((run/'split.json').read_text());train=split.get('train',{})
    if not train:p.error('no training split')
    params={n:json.loads((data/n/'params.json').read_text()) for n in train}
    if a.base_cases:
        names=a.base_cases
        if len(set(names)) != len(names) or any(n not in train for n in names):p.error('base cases must be distinct training cases')
    else:
        if any('Noise' not in d or not isinstance(d['Noise'],(int,float)) for d in params.values()):p.error('provide --base-cases because Noise is missing')
        names=[]
        ordered=sorted(train,key=lambda n:params[n]['Noise'])
        for frac in (.1,.5,.9):
            name=ordered[round(frac*(len(ordered)-1))]
            if name not in names:names.append(name)
    ends=[max(map(float,t)) for t in train.values() if t]
    if not ends:p.error('training cases have no times')
    times=a.times if a.times else [float(x) for x in np.quantile(ends,[.1,.25])]
    if any(not np.isfinite(t) or t<=0 for t in times):p.error('times must be finite and positive')
    # Distinct output indices are retained even for equal requested times.
    plan=[]
    for i,t in enumerate(times):
        for j,name in enumerate(names):
            dest=out/f'time_{i+1:02d}'/f'base_{j+1:02d}_{name}'
            cmd=[sys.executable,str(EFFECT),'--run',str(run),'--data',str(data),'--output',str(dest),
                 '--params','POT_LEFT','--parts','oat','data','--data-roles','train','val',
                 '--base-case',name,'--t-eval',str(t),'--samples',str(a.samples),'--oat-points',str(a.points),'--steps',str(a.steps)]
            plan.append({'time_ms':t,'base_case':name,'base_parameters':params[name],
                         'fraction_training_ended_before_time':float(np.mean(np.asarray(ends)<t)),
                         'output':str(dest),'command':cmd})
    print(json.dumps({'base_cases':names,'times_ms':times,'runs':len(plan)},indent=2),flush=True)
    if a.dry_run:
        for row in plan:print(shlex.join(row['command']))
        return
    if out.exists() and any(out.iterdir()):p.error('output directory must be empty; choose a fresh directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2,allow_nan=False)+'\n')
    runs=[]
    for row in plan:
        print('\n>>> '+shlex.join(row['command']),flush=True)
        proc=subprocess.run(row['command'])
        if proc.returncode:raise SystemExit(f"Failed: {row['base_case']} at {row['time_ms']} ms; exit {proc.returncode}. Earlier outputs remain in {out}.")
        summary=json.loads((Path(row['output'])/'summary.json').read_text())
        runs.append({'time_ms':row['time_ms'],'base_case':row['base_case'],
                     'fraction_training_ended_before_time':row['fraction_training_ended_before_time'],
                     'n_moose_cases':summary.get('data_cases'), 'effects':summary.get('oat_effects',{}).get('POT_LEFT',{}),
                     'surrogate_vs_moose':summary.get('data_vs_surrogate',{}).get('POT_LEFT',{}), 'report':str(Path(row['output'])/'report.md')})
    result={'runs':runs,'notes':['Base cases chosen from the training split, not test; low/median/high Noise are not a full design.',
             'OAT uses training parameter ranges; L1o and other derived parameters follow the generator, so voltage is not independently isolated.',
             'No trajectories or uncertainty calibration implied; visual JPGs are relatively scaled.',
             'Reference data uses nearest saved frame among train/val cases that reach target time, with no explicit time-distance tolerance.',
             'Observed MOOSE trends are case associations, potentially confounded and affected by missingness/censoring.',
             '21 points cover the full training voltage range; they are not a statistically estimated critical voltage.']}
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Completed:',out/'summary.json')


if __name__=='__main__':main()
