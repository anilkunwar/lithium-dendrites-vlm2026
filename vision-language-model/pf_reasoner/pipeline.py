#!/usr/bin/env python3
"""Whole PF-Reasoner workflow in one command: laws -> case selection -> case readings -> counterfactual plans ->
evaluation of finished counterfactual runs -> one report.

  1. laws       laws.py over all cases (features from the eta JPGs, Qwen proposes laws, code judges them on
                held-out cases, law book updated). With fewer than --min-cases cases only the features are needed
                and this step is skipped. --no-laws-qwen computes features and rechecks the law book without Qwen.
  2. select     --cases (names or patterns), otherwise --n-cases cases spread over the final classes (dendritic,
                transitional, uniform in turn) and, within a class, over POT_LEFT.
  3. read       run_case.py on every selected case (observe, theorize, critique, forecast, hidden).
  4. propose    counterfactual.py propose on the selected cases that came from the current generator (sigma,
                width_elements, seed in params.json), at most --n-cf, dendritic and transitional cases first; the
                law book is passed so experiments can test its laws. MOOSE inputs are written, nothing is run.
  5. evaluate   counterfactual.py evaluate for every plan whose counterfactual cases are already converted in
                --data (run them with MOOSE and step0 in between, then rerun this command).
pipeline_report.md collects everything, including the MOOSE inputs still waiting to be run.

Rerunning the same command continues: finished steps are kept (state.json; run_case.py keeps its own finished
stages, so step 3 only repeats what failed); --redo STEP repeats a step; step 5 runs again whenever new
counterfactual cases appear.

Run from pf_reasoner/:
python pipeline.py --data ../data
python pipeline.py --data ../data --n-cases 6 --n-cf 2 --lang Chinese --moose-dir ../../phase-field-model/MooseProject/generated_inputs
python pipeline.py --data ../data --cases case_012 case_040 --steps read propose
python pipeline.py --data ../data --run-args "--samples 3 --frames 10" --reason-model qwen3-vl:32b-thinking

Outputs in --output (default <data>/summary/pf_pipeline/): pipeline_report.md, state.json, logs/<step>.log,
laws/, cases/<case>/ (run_case.py), counterfactual/<case>/ (plan, inputs, evaluation).
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import glob
import json
import os
import shlex
import subprocess
import sys

from qwen_client import add_args, from_args

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ("laws", "select", "read", "propose", "evaluate")
GENERATOR_KEYS = ("POT_LEFT", "Noise", "sigma", "width_elements", "seed")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="../data")
    p.add_argument("--output", help="default: <data>/summary/pf_pipeline")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    p.add_argument("--redo", nargs="*", choices=STEPS, default=[], help="repeat these steps even if done")
    # selection
    p.add_argument("--cases", nargs="+", help="case names or patterns to read (default: chosen by --n-cases)")
    p.add_argument("--n-cases", type=int, default=4)
    p.add_argument("--n-cf", type=int, default=2, help="cases that get counterfactual plans")
    p.add_argument("--n-experiments", type=int, default=3, help="experiments per counterfactual plan")
    p.add_argument("--min-cases", type=int, default=8, help="laws.py needs at least this many cases")
    p.add_argument("--moose-dir", help="also write the counterfactual .i / .json files here")
    # models
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--num-ctx", type=int, default=32768)
    p.add_argument("--vision-model", default="qwen3-vl:30b-a3b-instruct")
    p.add_argument("--reason-model", default="qwen3-vl:30b-a3b-thinking")
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--no-laws-qwen", action="store_true", help="laws.py without Qwen (features and law book recheck)")
    p.add_argument("--no-eval-qwen", action="store_true", help="counterfactual evaluation without Qwen's reading")
    p.add_argument("--lang", default="English")
    # data
    p.add_argument("--source", choices=["auto", "npy", "jpg"], default="jpg", help="run_case.py data source")
    p.add_argument("--jpg-size", type=int, default=256)
    p.add_argument("--domain-um", type=float, nargs=2)
    p.add_argument("--template", help="MOOSE template (default: phase-field-model/template.i)")
    # pass-through
    p.add_argument("--laws-args", default="", help="extra laws.py arguments (quoted)")
    p.add_argument("--run-args", default="", help="extra run_case.py arguments (quoted)")
    p.add_argument("--cf-args", default="", help="extra counterfactual.py propose arguments (quoted)")
    add_args(p)
    a = p.parse_args(argv)
    a.output = a.output or os.path.join(a.data, "summary", "pf_pipeline")
    # the scripts run with cwd = pf_reasoner/, so pass absolute paths
    for k in ("data", "output", "template", "moose_dir"):
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    return a


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.root = a.output
        os.makedirs(os.path.join(self.root, "logs"), exist_ok=True)
        self.state_path = os.path.join(self.root, "state.json")
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else \
            {"started": datetime.datetime.now().isoformat(timespec="seconds"), "done": {}, "selected": [],
             "read": {}, "plans": {}, "evaluated": {}}
        self.lawbook = os.path.join(a.data, "summary", "laws", "lawbook.json")

    def save(self):
        with open(self.state_path, "w") as f:
            json.dump(self.state, f, indent=2)

    def qwen_args(self):
        """Ollama options passed to every script."""
        return ["--host", self.a.host, "--timeout", self.a.timeout, "--num-ctx", self.a.num_ctx,
                "--retries", self.a.retries, "--keep-alive", self.a.keep_alive,
                *self.common("no-unload")]

    def check_models(self):
        a, need = self.a, set()
        if "laws" in a.steps and not a.no_laws_qwen:
            need.add(a.reason_model)
        if {"read", "propose"} & set(a.steps):
            need.add(a.reason_model)
        if "read" in a.steps or ("evaluate" in a.steps and not a.no_eval_qwen):
            need.add(a.vision_model)
        if need:
            from_args(a, None).check_models(need)

    def common(self, *keys):
        a, out = self.a, []
        for k in keys:
            v = getattr(a, k.replace("-", "_"))
            if v is None or v is False:
                continue
            out += [f"--{k}"] if v is True else [f"--{k}", *map(str, v)] if isinstance(v, list) else [f"--{k}", str(v)]
        return out

    def call(self, step, script, args, fail_ok=False):
        """Run one script with this Python; output goes to the console and to logs/<step>.log."""
        cmd = [sys.executable, os.path.join(HERE, script)] + [str(x) for x in args]
        log = os.path.join(self.root, "logs", f"{step}.log")
        print(f"\n=== {step}: {' '.join(shlex.quote(c) for c in cmd)}\n    log: {log}", flush=True)
        with open(log, "a") as f:
            f.write(f"\n# {datetime.datetime.now().isoformat(timespec='seconds')} {' '.join(cmd)}\n")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=HERE)
            for line in proc.stdout:
                sys.stdout.write(line)
                f.write(line)
            code = proc.wait()
        if code != 0:
            self.save()
            if fail_ok:
                print(f"[WARN] {step} failed (exit {code}); see {log}. Continuing.")
                return False
            raise SystemExit(f"{step} failed (exit {code}); see {log}. Fix it and rerun the same command to continue.")
        return True

    def todo(self, step):
        return step in self.a.steps and (step in self.a.redo or not self.state["done"].get(step))

    def cases(self):
        d = self.a.data
        return sorted(n for n in os.listdir(d) if os.path.isfile(os.path.join(d, n, "params.json"))
                      and glob.glob(os.path.join(d, n, "image_files", "eta", "eta_t*")))

    def params(self, name):
        return json.load(open(os.path.join(self.a.data, name, "params.json")))

    # ------------------------------------------------------------ steps
    def laws(self):
        n = len(self.cases())
        if n < self.a.min_cases:
            print(f"[laws] {n} cases with eta images < --min-cases {self.a.min_cases}: skipped")
            self.state["done"]["laws"] = {"skipped": f"{n} cases"}
            return
        out = os.path.join(self.root, "laws")
        args = ["--data", os.path.abspath(self.a.data), "--output", os.path.abspath(out), "--min-cases", self.a.min_cases,
                "--reason-model", self.a.reason_model, "--lang", self.a.lang, *self.qwen_args(),
                *self.common("jpg-size", "domain-um", "template", "no-think", "reason-temperature")]
        if self.a.no_laws_qwen:
            args.append("--no-qwen")
        self.call("laws", "laws.py", args + shlex.split(self.a.laws_args))
        self.state["done"]["laws"] = {"output": out, "date": datetime.date.today().isoformat()}

    def select(self):
        names = self.cases()
        if self.a.cases:
            pick = [n for n in names if any(fnmatch.fnmatch(n, p) for p in self.a.cases)]
        else:
            feats_path = os.path.join(self.root, "laws", "features.json")
            feats = json.load(open(feats_path)) if os.path.exists(feats_path) else {}
            by = {}
            for n in names:
                cls = feats.get(n, {}).get("obs", {}).get("class_final", "unknown")
                by.setdefault(cls, []).append(n)
            for cls in by:
                by[cls].sort(key=lambda n: self.params(n).get("POT_LEFT", 0.0))
            order = [c for c in ("dendritic", "transitional", "uniform", "unknown", "none") if c in by]
            pick, k = [], 0
            while len(pick) < min(self.a.n_cases, len(names)):
                progressed = False
                for c in order:
                    lst = by[c]
                    # spread over POT_LEFT inside a class: take from alternating ends, then the middle
                    idx = [0, len(lst) - 1, len(lst) // 2][k % 3] if lst else None
                    if lst and len(pick) < self.a.n_cases:
                        pick.append(lst.pop(idx if idx < len(lst) else 0))
                        progressed = True
                k += 1
                if not progressed:
                    break
        if not pick:
            raise SystemExit("no cases selected (need data/<case>/params.json and eta images)")
        self.state["selected"] = pick
        self.state["done"]["select"] = True
        print(f"[select] {', '.join(pick)}")

    def read(self):
        # run_case.py keeps its finished stages, so a rerun only repeats the stages that failed (e.g. Ollama errors)
        for name in self.state["selected"]:
            out = os.path.join(self.root, "cases", name)
            args = ["--case", os.path.abspath(os.path.join(self.a.data, name)), "--output", os.path.abspath(out),
                    "--vision-model", self.a.vision_model, "--reason-model", self.a.reason_model, "--lang", self.a.lang,
                    *self.qwen_args(), *self.common("source", "jpg-size", "domain-um", "template", "no-think",
                                                    "temperature", "reason-temperature")]
            if "read" in self.a.redo:
                args.append("--overwrite")
            ok = self.call(f"read_{name}", "run_case.py", args + shlex.split(self.a.run_args), fail_ok=True)
            self.state["read"][name] = "done" if ok else "failed"
            self.save()
        self.state["done"]["read"] = True

    def propose(self):
        cls = {}
        feats_path = os.path.join(self.root, "laws", "features.json")
        if os.path.exists(feats_path):
            cls = {n: r["obs"].get("class_final") for n, r in json.load(open(feats_path)).items()}
        rank = {"dendritic": 0, "transitional": 1}
        cand = [n for n in self.state["selected"] if all(k in self.params(n) for k in GENERATOR_KEYS)
                and not self.params(n).get("counterfactual")]
        skipped = [n for n in self.state["selected"] if n not in cand]
        if skipped:
            print(f"[propose] not from the current generator or already counterfactual, skipped: {', '.join(skipped)}")
        cand.sort(key=lambda n: rank.get(cls.get(n), 2))
        for name in cand[:self.a.n_cf]:
            if name in self.state["plans"] and "propose" not in self.a.redo:
                continue
            out = os.path.join(self.root, "counterfactual", name)
            args = ["propose", "--case", os.path.abspath(os.path.join(self.a.data, name)), "--output", os.path.abspath(out),
                    "--n", self.a.n_experiments, "--reason-model", self.a.reason_model, "--lang", self.a.lang,
                    *self.qwen_args(), *self.common("jpg-size", "domain-um", "template", "no-think", "moose-dir",
                                                    "reason-temperature")]
            if os.path.exists(self.lawbook):
                args += ["--lawbook", os.path.abspath(self.lawbook)]
            if self.call(f"propose_{name}", "counterfactual.py", args + shlex.split(self.a.cf_args), fail_ok=True):
                self.state["plans"][name] = os.path.join(out, "plan.json")
            self.save()
        self.state["done"]["propose"] = True

    def evaluate(self):
        for name, plan_path in self.state["plans"].items():
            if not os.path.exists(plan_path):
                continue
            plan = json.load(open(plan_path))
            ready = sorted(c for c in plan["case_names"] if os.path.isdir(os.path.join(self.a.data, c, "image_files", "eta")))
            if not ready:
                print(f"[evaluate] {name}: no counterfactual run converted yet ({', '.join(plan['case_names'])})")
                continue
            if self.state["evaluated"].get(name) == ready and "evaluate" not in self.a.redo:
                continue
            args = ["evaluate", "--plan", os.path.abspath(plan_path), "--data", os.path.abspath(self.a.data),
                    "--vision-model", self.a.vision_model, "--lang", self.a.lang, *self.qwen_args(),
                    *self.common("jpg-size", "domain-um", "template", "temperature")]
            if self.a.no_eval_qwen:
                args.append("--no-qwen")
            if self.call(f"evaluate_{name}", "counterfactual.py", args, fail_ok=True):
                self.state["evaluated"][name] = ready
            self.save()

    # ------------------------------------------------------------ report
    def report(self):
        a, st = self.a, self.state
        rel = lambda p: os.path.relpath(p, self.root)
        L = [f"# PF-Reasoner pipeline", "", f"Data: {os.path.abspath(a.data)}; started {st['started']}, updated "
             f"{datetime.datetime.now().isoformat(timespec='seconds')}. Models: observer `{a.vision_model}`, reasoning "
             f"`{a.reason_model}`. Verdicts in every linked report come from code; Qwen's text is a draft.", ""]
        # laws
        L += ["## 1. Laws across cases", ""]
        lr = os.path.join(self.root, "laws", "laws.json")
        if os.path.exists(lr):
            d = json.load(open(lr))
            L += [f"[laws/report.md](laws/report.md): {len(d['fit_cases'])} fit / {len(d['holdout_cases'])} held-out cases.", ""]
            for r in d["laws"]:
                L.append(f"- {r['fit_id']} `{r['target']} = {r['expression']}`: **{r['judge']['verdict']}** "
                         f"(held-out {r['judge']['holdout']}) - {r['statement']}")
            for r in d["rechecked"]:
                L.append(f"- law book {r['law']}: {r['verdict']} on these data (held-out {r.get('holdout')})")
        else:
            L.append(f"Not run ({st['done'].get('laws', 'not requested')}).")
        if os.path.exists(self.lawbook):
            L += ["", f"Law book: {len(json.load(open(self.lawbook)))} laws in `{self.lawbook}`."]
        # cases
        L += ["", "## 2. Case readings", "", "| case | events verified / refuted / other | hypotheses supported / refuted | "
              "review | forecast skill vs persistence | hidden c / E score |", "|---|---|---|---|---|---|"]
        for name in st["selected"]:
            d = os.path.join(self.root, "cases", name)
            row = [f"[{name}]({rel(os.path.join(d, 'report.md'))})" if os.path.exists(os.path.join(d, "report.md")) else name]
            ev = load(os.path.join(d, "events.json"))
            if ev:
                s = [e["status"] for e in ev["events"]]
                row.append(f"{s.count('verified')} / {s.count('refuted')} / {len(s) - s.count('verified') - s.count('refuted')}")
            else:
                row.append(st["read"].get(name, "-"))
            th = latest_theory(d)
            row.append(f"{sum(h['verdict'] == 'supported' for h in th['ledger'])} / "
                       f"{sum(h['verdict'] == 'refuted' for h in th['ledger'])}" if th else "-")
            crit = sorted(glob.glob(os.path.join(d, "critique*.json")))
            rv = load(crit[-1])["review"] if crit else None
            row.append(rv["verdict"] if rv else "-")
            bl = load(os.path.join(d, "blind.json")) or {}
            sk = [f"{f['skill_vs_persistence']:.2f}" for f in bl.get("forecast", []) if f.get("skill_vs_persistence") is not None]
            row.append(", ".join(sk) or "-")
            h = bl.get("hidden") or {}
            row.append(f"{h['lowest_c']['c_score']:.2f} / {h['strongest_field']['E_score']:.2f}" if "lowest_c" in h else "-")
            L.append("| " + " | ".join(row) + " |")
        # counterfactual
        L += ["", "## 3. Counterfactual experiments", ""]
        waiting = []
        for name, plan_path in st["plans"].items():
            plan = load(plan_path)
            if not plan:
                continue
            out = os.path.dirname(plan_path)
            L.append(f"- {name}: [plan]({rel(os.path.join(out, 'plan.md'))})")
            ev = load(os.path.join(out, "evaluation.json"))
            res = {r["id"]: r for r in (ev or {}).get("results", [])}
            for cname, x in zip(plan["case_names"], plan["plan"]["experiments"]):
                r = res.get(x["id"])
                state = r.get("outcome", r["status"]) if r else "waiting for the MOOSE run"
                L.append(f"  - {x['id']} `{cname}` ({x['intervention']['kind']}): {state}")
                if not os.path.isdir(os.path.join(a.data, cname)):
                    waiting.append(os.path.join(out, f"{cname}.i"))
            if ev:
                L.append(f"  - [evaluation]({rel(os.path.join(out, 'evaluation.md'))})")
        if not st["plans"]:
            L.append("No plans.")
        if waiting:
            L += ["", "MOOSE inputs still to run (then convert with step0 into the data folder and rerun this pipeline):", ""]
            L += [f"- `{w}`" for w in waiting]
        with open(os.path.join(self.root, "pipeline_report.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        print(f"\n[OK] {os.path.join(self.root, 'pipeline_report.md')}")


def load(path):
    return json.load(open(path)) if path and os.path.exists(path) else None


def latest_theory(d):
    """The final theory of a case reading: the last revision of sample 0, else sample 0."""
    revs = sorted(glob.glob(os.path.join(d, "theory_s0_r*.json")), key=lambda p: int(p.rsplit("_r", 1)[1][:-5]))
    return load(revs[-1] if revs else os.path.join(d, "theory_s0.json"))


def main(argv=None):
    a = parse_args(argv)
    pl = Pipeline(a)
    pl.check_models()
    try:
        if pl.todo("laws"):
            pl.laws()
            pl.save()
        if pl.todo("select") or a.cases or (not pl.state["selected"] and {"read", "propose"} & set(a.steps)):
            pl.select()
            pl.save()
        if "read" in a.steps:
            pl.read()
        if "propose" in a.steps:
            pl.propose()
        if "evaluate" in a.steps:
            pl.evaluate()
    finally:
        pl.save()
        pl.report()


if __name__ == "__main__":
    main()
