#!/usr/bin/env python3
"""Train, validate, improve, test and study a forward morphology diffusion surrogate."""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
SCRIPTS=HERE.parent/'param_diffusion'


def run(script, args, log):
    command=[sys.executable,str(script)]+[str(v) for v in args]
    print('\n>>> '+shlex.join(command),flush=True)
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as f:
        f.write('\n$ '+shlex.join(command)+'\n');f.flush()
        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            print(line,end='',flush=True);f.write(line);f.flush()
        code=proc.wait()
    if code: raise RuntimeError(f'{script.name} failed with exit {code}; see {log}')


def memory_available():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'): return int(line.split()[1])*1024
    except OSError: pass
    return None


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--run',required=True)
    p.add_argument('--steps',type=int,default=20000);p.add_argument('--extra-steps',type=int,default=20000)
    p.add_argument('--max-rounds',type=int,default=2);p.add_argument('--min-rounds',type=int,default=1,help='minimum number of train/validation rounds before stopping on pass')
    p.add_argument('--size',type=int,default=64)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--samples',type=int,default=16,help='samples per validation condition')
    p.add_argument('--max-times',type=int,default=8);p.add_argument('--test-samples',type=int,default=4)
    p.add_argument('--test-max-front-error',type=float,default=.05,help='predeclared maximum mean test front error, fraction of width')
    p.add_argument('--test-min-eta-iou',type=float,default=.7,help='predeclared minimum mean test eta IoU')
    p.add_argument('--effect-params',nargs='+',default=['POT_LEFT','Noise','sigma','width_elements'],help='independent parameters considered for OAT scans')
    p.add_argument('--validation-only',action='store_true',help='stop after validation; do not touch the test split or run parameter scans')
    p.add_argument('--t-eval',type=float,help='effect-study time in ms; default training-case 25th percentile duration')
    p.add_argument('--train-args',default='',help='advanced train.py arguments; do not override workflow-controlled arguments')
    p.add_argument('--qwen-model',help='optional Ollama model for effect interpretation')
    p.add_argument('--allow-memory-risk',action='store_true',help='continue despite estimated high RAM usage')
    a=p.parse_args()
    if min(a.steps,a.extra_steps,a.max_rounds,a.size,a.batch_size,a.samples,a.max_times,a.test_samples)<1: p.error('steps, sizes, rounds and samples must be positive')
    if not 0 <= a.test_min_eta_iou <= 1 or a.test_max_front_error < 0: p.error('invalid test thresholds')
    if not 1 <= a.min_rounds <= a.max_rounds: p.error('--min-rounds must be between 1 and --max-rounds')
    if a.size % 8: p.error('--size must be divisible by 8 for the default model')
    controlled={'--data','--output','--steps','--variables','--size','--batch-size','--seed','--resume','--val-cases','--test-cases','--cases','--val-frac','--test-frac','--eta-channel','--no-eta-channel'}
    extra=shlex.split(a.train_args)
    if any(v.split('=')[0] in controlled for v in extra): p.error('--train-args contains a workflow-controlled argument')
    root=Path(a.run).resolve();data=Path(a.data).resolve();settings=root/'workflow_settings.json'
    expected={k:v for k,v in vars(a).items() if k not in ('allow_memory_risk','run','data')}
    expected.update(data=str(data),run=str(root))
    if settings.exists():
        saved=json.loads(settings.read_text())
        saved.setdefault('min_rounds',1)  # Runs created before --min-rounds keep the original behavior.
        if saved!=expected: p.error('workflow settings differ from existing run; use original arguments or a new --run')
    elif root.exists() and any(root.iterdir()): p.error('run directory is not empty; use a new --run')
    root.mkdir(parents=True,exist_ok=True)
    if not settings.exists(): save(settings,expected)
    audit=root/'data_audit.json'
    if not audit.exists():
        run(HERE/'audit_surrogate_data.py',['--data',data,'--output',audit,'--size',a.size,'--variables','eta'],root/'workflow_logs'/'audit.log')
    info=json.loads(audit.read_text())
    if info['usable_cases']<3: raise RuntimeError('At least three independent cases are needed for train, validation and test')
    if not info['identical_parameter_schemas'] or info['cases_with_nonnumeric_parameters']:
        raise RuntimeError('Parameter schemas differ or contain nonnumeric values; inspect data_audit.json before training')
    avail=memory_available(); required=info['estimated_raw_float32_image_gib']*1024**3
    print(f"Audit: {info['usable_cases']} cases, {info['frames']} frames, minimum image tensor storage {info['estimated_raw_float32_image_gib']:.2f} GiB.",flush=True)
    if avail and required>avail*.45 and not a.allow_memory_risk:
        raise RuntimeError(f'Estimated image tensors alone exceed 45% of currently available RAM ({avail/1024**3:.1f} GiB). Lower --size or use a machine with more memory; --allow-memory-risk overrides this conservative stop.')
    if (root/'workflow_final.json').exists():
        print('Workflow already finished. See',root/'workflow_final.json');return
    passed=None; last=None
    for n in range(1,a.max_rounds+1):
        target=a.steps+(n-1)*a.extra_steps
        rd=root/'workflow'/f'round_{n}'; validation=rd/'validation'; vsummary=validation/'summary.json'
        if not vsummary.exists():
            checkpoint=root/'checkpoints'/'last.pt'
            if not checkpoint.exists() and (root/'config.json').exists():
                raise RuntimeError('Training artifacts exist but no restart checkpoint; use a new --run or restore the checkpoint')
            cmd=['--data',data,'--output',root,'--steps',target,'--variables','eta','--size',a.size,
                 '--batch-size',a.batch_size,'--seed',a.seed]+extra
            if checkpoint.exists(): cmd+=['--resume']
            run(SCRIPTS/'train.py',cmd,root/'workflow_logs'/f'round_{n}_train.log')
            run(SCRIPTS/'validate_surrogate.py',['--run',root,'--data',data,'--output',validation,
                '--samples',a.samples,'--max-times',a.max_times,'--no-qwen'],root/'workflow_logs'/f'round_{n}_validate.log')
        val=json.loads(vsummary.read_text()); crit=val.get('criteria',{})
        required_criteria=('class_agreement','coverage_front_mean','front_monotonic')
        failures=[f"{name}: {crit.get(name,{}).get('value')} (passed={crit.get(name,{}).get('passed')})"
                  for name in required_criteria if crit.get(name,{}).get('passed') is not True]
        last={'round':n,'validation':str(vsummary),'criteria':{k:crit.get(k) for k in required_criteria},'failed_or_unevaluated':failures}
        rd.mkdir(parents=True,exist_ok=True);save(rd/'decision.json',last)
        print(f"Round {n}: {'PASS' if not failures else 'NOT PASSED'}",flush=True)
        if failures:
            for reason in failures: print(' ',reason,flush=True)
        elif n < a.min_rounds:
            print(f'Continuing to required minimum of {a.min_rounds} rounds for a matched training budget.',flush=True)
        else:
            passed=n;break
    if passed is None:
        save(root/'workflow_final.json',{'status':'validation_not_passed','last':last,
            'next':'Inspect validation; automatic extra training exhausted. Use a new run to change settings; do not tune on test data.'})
        print('Validation did not pass. Test and parameter studies were not run; see workflow_final.json.')
        return
    if a.validation_only:
        save(root/'workflow_final.json',{'status':'validation_passed_validation_only','round':passed,
            'validation':str(root/'workflow'/f'round_{passed}'/'validation'/'summary.json'),
            'next':'Compare competing models on validation; use a new independent test set once after model selection.'})
        print('Validation passed. Validation-only mode: no test evaluation or parameter scan.')
        return
    test=root/'workflow'/'test'
    if not (test/'summary.json').exists():
        run(SCRIPTS/'evaluate.py',['--run',root,'--data',data,'--split','test','--num-samples',a.test_samples,'--output',test],root/'workflow_logs'/'test.log')
    test_summary=json.loads((test/'summary.json').read_text())
    metrics=test_summary.get('metrics',{})
    front=metrics.get('front_err',{}).get('mean'); iou=metrics.get('eta_iou',{}).get('mean')
    test_fail=[]
    if front is None or front>a.test_max_front_error: test_fail.append(f'front_err={front} (max {a.test_max_front_error})')
    if iou is None or iou<a.test_min_eta_iou: test_fail.append(f'eta_iou={iou} (min {a.test_min_eta_iou})')
    if test_fail:
        save(root/'workflow_final.json',{'status':'test_not_passed','round':passed,'test':str(test/'summary.json'),
             'failures':test_fail,'next':'Do not tune repeatedly on this test set. Improve using validation only, then evaluate once on a new untouched independent test set.'})
        print('Independent test did not pass; parameter exploration stopped:', '; '.join(test_fail))
        return
    train_names=set(json.loads((root/'split.json').read_text())['train'])
    training_cases=[case for case in info['cases'] if case['case'] in train_names]
    effect_params=[name for name in a.effect_params
                   if len({case['params'][name] for case in training_cases if name in case['params']})>1]
    if not effect_params:
        save(root/'workflow_final.json',{'status':'no_varying_effect_parameters','round':passed,'test':str(test/'summary.json'),
             'next':'Requested parameters are missing or constant; choose valid independent parameters for a new run.'})
        print('No requested parameter varies in data; parameter study stopped.')
        return
    effect=root/'workflow'/'parameter_effects'
    if not (effect/'summary.json').exists():
        cmd=['--run',root,'--data',data,'--parts','oat','data','--output',effect,'--samples',4,'--batch-size',a.batch_size,'--params']+effect_params
        if a.t_eval is not None: cmd+=['--t-eval',a.t_eval]
        if a.qwen_model: cmd+=['--qwen','--qwen-model',a.qwen_model,'--lang','Chinese']
        run(SCRIPTS/'effect_study.py',cmd,root/'workflow_logs'/'effects.log')
    save(root/'workflow_final.json',{'status':'validation_passed_test_and_exploration_completed','round':passed,
         'validation':str(root/'workflow'/f'round_{passed}'/'validation'/'summary.json'),
         'test':str(test/'summary.json'),'parameter_effects':str(effect/'report.md'),
         'notes':['Validation is an operational screen, not proof of physical correctness.',
                  'Inspect independent test results before relying on parameter scans.',
                  'Parameter scans are surrogate predictions; validate candidates with MOOSE and theory.',
                  'JPG field scales are relative; effect study concerns morphology, not absolute concentration.',
                  'Test results must not guide iterative tuning; use new untouched cases after any revision.']})
    print('Completed. Read',root/'workflow_final.json')


if __name__=='__main__':main()
