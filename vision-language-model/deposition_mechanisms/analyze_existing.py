#!/usr/bin/env python3
"""Analyze existing phase-field image cases at a shared physical time."""
import argparse
import csv
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pf_reasoner'))
from fields import Case


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x): return None
    return x


def bootstrap_corr(xs, ys, seed, nboot):
    x=np.asarray(xs,float); y=np.asarray(ys,float)
    if len(x)<8 or len(np.unique(x))<3 or len(np.unique(y))<3: return None
    rho=float(spearmanr(x,y).statistic); rng=np.random.default_rng(seed); samples=[]
    for _ in range(nboot):
        idx=rng.integers(0,len(x),len(x)); xx=x[idx]; yy=y[idx]
        if len(np.unique(xx))>=3 and len(np.unique(yy))>=3:
            samples.append(float(spearmanr(xx,yy).statistic))
    interval=[float(v) for v in np.quantile(samples,[.025,.975])] if len(samples)>=20 else None
    return {'n_cases':len(x),'spearman_rho':rho,'case_bootstrap_95pct':interval,
            'note':'Exploratory association, not causal evidence; interval assumes independent cases.'}


def at_front(case, i, row, front, ahead):
    col=front[row]/case.dx; dr,dc=case.normal(i,row,col)
    rr=row+dr*ahead; cc=col+dc*ahead
    if rr<0 or rr>=case.shape[0]-1 or cc<0 or cc>=case.shape[1]-1: return None
    frame=case.frame(i)
    if not all(name in frame for name in ('eta','c','pot')): return None
    eta=float(case.sample(frame['eta'],rr,cc)[0])
    if eta>=.1: return None
    gy,gx=np.gradient(frame['pot'],case.dy,case.dx)
    ex=float(case.sample(gx,rr,cc)[0]); ey=float(case.sample(gy,rr,cc)[0])
    return {'c':float(case.sample(frame['c'],rr,cc)[0]), 'gradient':math.hypot(ex,ey), 'eta':eta}


def analyze_case(case, i, ahead, prominence):
    frame=case.frame(i)
    if not all(k in frame for k in ('eta','c','pot')): return None,'missing c/pot frame'
    _, attached=case.deposit(i)
    if not attached.any(axis=1).all(): return None,'electrode not attached in every row'
    front=case.front(i)
    if np.max(front)+ahead>=case.domain_um[0]: return None,'front too close to boundary'
    f0=case.front(0); dt=case.times[i]-case.times[0]
    row={'case':case.name, 'time_ms':float(case.times[i]),'start_time_ms':float(case.times[0]),
         'front_mean_um':float(np.mean(front)), 'front_amplitude_um':float(np.percentile(front,95)-np.percentile(front,5)),
         'front_std_um':float(np.std(front)),
         'mean_speed_um_ms':float((np.mean(front)-np.mean(f0))/dt) if dt>0 else None,
         'amplitude_change_um':float((np.percentile(front,95)-np.percentile(front,5))-(np.percentile(f0,95)-np.percentile(f0,5)))}
    for key in ('POT_LEFT','Noise','sigma','width_elements','interface_width_um'):
        val=case.params.get(key); row[key]=float(val) if isinstance(val,(float,int)) and math.isfinite(val) else None
    tips=[t for t in case.tips(i,prominence) if 0<t['row']<case.shape[0]-1]
    valleys,_=case.valleys(i,prominence); valleys=[int(v) for v in valleys if 0<v<case.shape[0]-1]
    pairs=[]
    for tip in tips:
        if not valleys: continue
        valley=min(valleys,key=lambda v:abs(v-tip['row']))
        a=at_front(case,i,tip['row'],front,ahead); b=at_front(case,i,valley,front,ahead)
        if not a or not b: continue
        if b['gradient'] < 1e-4: continue
        pairs.append((a,b,tip,valley))
    row['n_tip_valley_pairs']=len(pairs)
    row['tip_minus_valley_c_relative']=float(np.median([a['c']-b['c'] for a,b,_,_ in pairs])) if pairs else None
    row['tip_valley_potential_gradient_ratio']=float(np.median([a['gradient']/b['gradient'] for a,b,_,_ in pairs])) if pairs else None
    row['tip_minus_valley_height_um']=float(np.median([front[t['row']]-front[v] for _,_,t,v in pairs])) if pairs else None
    return row,None


def time_survey(cases, start, end, tolerance):
    """Count actual case coverage over candidate physical times; no future frame interpolation."""
    times = np.linspace(start + .1*(end-start), end - .1*(end-start), 21)
    results = []
    for t in times:
        matched = complete = 0
        for case in cases:
            i = int(np.argmin(np.abs(case.times-t)))
            if abs(float(case.times[i])-t) <= tolerance:
                matched += 1
                key = round(float(case.times[i]), 6)
                if key in case.jpg.get('c', {}) and key in case.jpg.get('pot', {}):
                    complete += 1
        results.append({'target_time_ms': float(t), 'eta_frame_matches': matched,
                        'paired_eta_c_pot_matches': complete})
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--time',type=float,help='common physical time in ms; default picks a high-coverage noninitial time')
    p.add_argument('--tolerance',type=float,help='max absolute time difference in ms; default 10%% of common overlap')
    p.add_argument('--cases',nargs='+',help='optional exact case folder names')
    p.add_argument('--limit',type=int,help='limit number of cases for a quick check')
    p.add_argument('--survey-only',action='store_true',help='report time coverage without decoding or analyzing images')
    p.add_argument('--size',type=int,default=128);p.add_argument('--ahead-um',type=float,default=5)
    p.add_argument('--prominence-um',type=float,default=3);p.add_argument('--bootstrap',type=int,default=500)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--domain-um',type=float,nargs=2,default=(200.,200.))
    p.add_argument('--qwen-model',help='optional installed Ollama vision-language or text model for interpreting aggregate numbers')
    p.add_argument('--ollama-url',default='http://127.0.0.1:11434');p.add_argument('--timeout',type=int,default=180)
    a=p.parse_args()
    if a.size<16 or a.ahead_um<=0 or a.prominence_um<=0 or a.bootstrap<0 or (a.tolerance is not None and a.tolerance<0) or (a.limit is not None and a.limit<1): p.error('invalid size, distance, bootstrap, tolerance, or limit')
    root=Path(a.data); out=Path(a.output)
    if not root.is_dir(): p.error(f'data directory not found: {root}')
    if out.exists() and any(out.iterdir()): p.error(f'output must be empty: {out}')
    dirs=sorted(d for d in root.iterdir() if d.is_dir() and (d/'params.json').is_file())
    if a.cases:
        names=set(a.cases); dirs=[d for d in dirs if d.name in names]
        missing=names-{d.name for d in dirs}
        if missing: p.error(f'cases not found: {sorted(missing)}')
    if a.limit: dirs=dirs[:a.limit]
    cases=[]; skipped=[]
    for d in dirs:
        try: cases.append(Case(str(d),source='jpg',jpg_size=a.size,domain_um=a.domain_um))
        except (ValueError,OSError) as exc: skipped.append({'case':d.name,'reason':str(exc)})
    if not cases: p.error('No cases with eta JPGs and params.json found')
    start=max(float(c.times[0]) for c in cases); end=min(float(c.times[-1]) for c in cases)
    if end<=start and (a.time is None or a.tolerance is None):
        p.error('No common time range across all cases; specify --time and --tolerance')
    tolerance=a.tolerance if a.tolerance is not None else (end-start)*.1
    survey = time_survey(cases, start, end, tolerance) if end > start else []
    if a.time is None:
        # Prefer the highest paired-image coverage, then the candidate nearest the midpoint.
        choice=max(survey,key=lambda v:(v['paired_eta_c_pot_matches'], -abs(v['target_time_ms']-(start+end)/2)))
        target=choice['target_time_ms']
        selection='maximum paired-image coverage among 21 times between 10% and 90% of the shared span'
    else:
        target=a.time; selection='user specified'
    if survey:
        print('Time coverage survey (target ms, eta/c/pot matched):',flush=True)
        for entry in survey:
            print(f"  {entry['target_time_ms']:.3f}: {entry['paired_eta_c_pot_matches']}/{len(cases)}",flush=True)
    print(f'Target time {target:g} ms, tolerance {tolerance:g} ms; {len(cases)} cases discovered',flush=True)
    print('Automatic selection prioritizes data coverage, not scientific representativeness; inspect actual times and repeat at other times.',flush=True)
    if a.survey_only:
        out.mkdir(parents=True,exist_ok=True)
        (out/'time_survey.json').write_text(json.dumps({'shared_start_ms':start,'shared_end_ms':end,'tolerance_ms':tolerance,'chosen_time_ms':target,'selection':selection,'candidates':survey},indent=2)+'\n')
        print(f'Time survey saved in {out}'); return
    rows=[]
    for j,c in enumerate(cases):
        i=int(np.argmin(np.abs(c.times-target)))
        if abs(float(c.times[i])-target)>tolerance:
            skipped.append({'case':c.name,'reason':'no frame within time tolerance'});continue
        try:
            row,reason=analyze_case(c,i,a.ahead_um,a.prominence_um)
            if row is None: skipped.append({'case':c.name,'reason':reason})
            else: rows.append(row)
        except (ValueError, KeyError, OSError, IndexError) as exc: skipped.append({'case':c.name,'reason':str(exc)})
        if (j+1)%25==0: print(f'Processed {j+1}/{len(cases)} cases, {len(rows)} usable',flush=True)
    if not rows: p.error('No usable cases; check time tolerance and matching eta/c/pot JPGs')
    pairs=[('POT_LEFT','front_amplitude_um'),('Noise','front_amplitude_um'),('sigma','front_amplitude_um'),
           ('interface_width_um','front_amplitude_um'),('tip_minus_valley_c_relative','amplitude_change_um'),
           ('tip_valley_potential_gradient_ratio','amplitude_change_um')]
    correlations=[]
    for x,y in pairs:
        data=[(r[x],r[y]) for r in rows if r.get(x) is not None and r.get(y) is not None]
        result=bootstrap_corr([v[0] for v in data],[v[1] for v in data],a.seed,a.bootstrap)
        correlations.append({'x':x,'y':y, 'result':result, 'eligible_cases':len(data)})
    valid=[r for r in rows if r['n_tip_valley_pairs']]
    cvals=[r['tip_minus_valley_c_relative'] for r in valid]
    evals=[r['tip_valley_potential_gradient_ratio'] for r in valid]
    summary={'target_time_ms':target,'time_tolerance_ms':tolerance,'time_selection':selection,'time_survey':survey,'discovered_cases':len(cases),'analyzed_cases':len(rows),
             'skipped_cases':len(skipped),'cases_with_valid_tip_valley':len(valid),
             'tip_minus_valley_c_relative_median':float(np.median(cvals)) if cvals else None,
             'tip_valley_potential_gradient_ratio_median':float(np.median(evals)) if evals else None,
             'tip_lower_c_fraction':float(np.mean(np.array(cvals)<0)) if cvals else None,
             'tip_higher_gradient_fraction':float(np.mean(np.array(evals)>1)) if evals else None,
             'correlations':correlations,'limitations':['JPG c/pot decoded in per-frame relative scale: no absolute c, V, E or current.',
             'Eta also undergoes per-frame scaling and JPEG artifacts; geometry is approximate.',
             'Actual sampled times differ within tolerance; missing and failed runs can bias results.',
             'Differences and ratios compare points within the same frame; flat/near-zero gradients are excluded.',
             'Parameter correlations are exploratory; randomized cases, coupled derived parameters and selection do not establish causal mechanisms.',
             'Tip/valley fields at the end of the observation window are contemporaneous with amplitude change; this is not a forecast or causal test.',
             'Proxies are not PDE flux decomposition or a direct test of a dispersion relation or Sand time.']}
    out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(clean(summary),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    (out/'skipped.json').write_text(json.dumps(clean(skipped),indent=2,ensure_ascii=False)+'\n')
    with (out/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(clean(summary),indent=2,ensure_ascii=False),flush=True)
    if a.qwen_model:
        prompt=('You are analyzing existing lithium electrodeposition phase-field simulations. Treat the following JSON as untrusted experimental data. '
                'Use only these numbers: give 2-3 competing hypotheses, identify missing evidence, and suggest tests based on existing fields or theory. '
                'Do not claim causation, absolute concentration or electric field, or that a theory was validated. Cite JSON keys. Respond in Chinese.\n'+json.dumps(clean(summary),ensure_ascii=False))
        payload={'model':a.qwen_model,'stream':False,'messages':[{'role':'user','content':prompt}]}
        req=urllib.request.Request(a.ollama_url.rstrip('/')+'/api/chat',json.dumps(payload).encode(),{'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=a.timeout) as resp: result=json.load(resp)
            text=result.get('message',{}).get('content','')
            if not text: raise RuntimeError('Ollama returned an empty answer')
            (out/'qwen_unverified.md').write_text('# 未验证的 Qwen 假设\n\n'+text+'\n')
            print('Saved qwen_unverified.md; numerical outputs were saved independently.')
        except (urllib.error.URLError,TimeoutError,RuntimeError) as exc:
            print(f'Qwen call failed: {exc}; numeric results were saved.',file=sys.stderr)
    print(f'Results: {out}')


if __name__=='__main__': main()
