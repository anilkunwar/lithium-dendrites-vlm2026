#!/usr/bin/env python3
"""Read-only inventory of JPG cases before training a forward diffusion surrogate."""
import argparse
import collections
import json
import math
from pathlib import Path


def files(case, var):
    out = {}
    for path in (case/'image_files'/var).glob(f'{var}_t*.jpg'):
        try: t=float(path.stem[len(var)+2:])
        except ValueError: continue
        if not math.isfinite(t): continue
        if t in out: raise ValueError(f'duplicate {var} time {t} in {case}')
        out[t]=path
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--size',type=int,default=128);p.add_argument('--variables',nargs='+',choices=['eta','c','pot'],default=['eta','c','pot'])
    p.add_argument('--eta-channel',action=argparse.BooleanOptionalAction,default=True)
    a=p.parse_args()
    if a.size<1 or (a.eta_channel and 'eta' not in a.variables) or len(set(a.variables))!=len(a.variables): p.error('invalid size, variables or eta-channel')
    root=Path(a.data);out=Path(a.output)
    if not root.is_dir(): p.error(f'data directory not found: {root}')
    if out.exists(): p.error(f'output exists: {out}; choose a fresh path')
    cases=[]; skipped=[]
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not (d/'params.json').is_file(): continue
        try:
            params=json.loads((d/'params.json').read_text())
            if not isinstance(params,dict): raise ValueError('params.json is not an object')
            alltimes=[set(files(d,v)) for v in a.variables];times=sorted(set.intersection(*alltimes))
            if not times: raise ValueError('no common time across requested image variables')
            invalid=[k for k,v in params.items() if not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v)]
            cases.append({'case':d.name,'frames':len(times),'first_time':times[0],'last_time':times[-1],
                          'params':params,'invalid_parameters':invalid,'parameter_keys':sorted(params)})
        except (ValueError,OSError,json.JSONDecodeError) as exc: skipped.append({'case':d.name,'reason':str(exc)})
    if not cases: p.error('no cases with params.json and matching JPGs found')
    keys=collections.Counter(tuple(c['parameter_keys']) for c in cases)
    frames=sum(c['frames'] for c in cases);channels=3*len(a.variables)+int(a.eta_channel)
    raw=frames*channels*a.size*a.size*4
    ranges={}
    common=set(cases[0]['parameter_keys'])
    for c in cases[1:]: common &= set(c['parameter_keys'])
    for k in sorted(common):
        values=[c['params'][k] for c in cases]
        if all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in values):
            ranges[k]={'min':min(values),'max':max(values),'distinct':len(set(values))}
    report={'data_root':str(root.resolve()),'variables':a.variables,'size':a.size,'eta_channel':a.eta_channel,
            'usable_cases':len(cases),'skipped_cases':len(skipped),'frames':frames,
            'frame_count_min':min(c['frames'] for c in cases),'frame_count_max':max(c['frames'] for c in cases),
            'final_time_min':min(c['last_time'] for c in cases),'final_time_max':max(c['last_time'] for c in cases),
            'identical_parameter_schemas':len(keys)==1,'parameter_schema_counts':[{'keys':list(k),'cases':v} for k,v in keys.most_common()],
            'cases_with_nonnumeric_parameters':sum(bool(c['invalid_parameters']) for c in cases),
            'parameter_ranges':ranges,'estimated_raw_float32_image_gib':raw/1024**3,
            'memory_note':'Lower bound for all loaded float32 image tensors only; training may require substantially more RAM/VRAM, plus temporary copies. Excludes GPU model and optimizer.',
            'limits':['No simulation success, physical validity, duplicate experiment families, or data leakage checks.',
                      'Parameters are metadata and may differ from rounded values used in MOOSE inputs.',
                      'JPG colors are individually scaled; c/pot cannot recover absolute fields.',
                      'Common timestamps count assumes exact numeric matching, as the existing data loader does.'],
            'cases':cases,'skipped':skipped}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('cases','skipped','parameter_ranges','parameter_schema_counts')},indent=2))
    print(f'Full report: {out}')


if __name__=='__main__':main()
