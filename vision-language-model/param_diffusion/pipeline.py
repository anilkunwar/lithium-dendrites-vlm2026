#!/usr/bin/env python3
"""Whole surrogate workflow in one command: train -> validate -> effect study -> pass? -> (train more) -> explore.

Round r:
  1. train.py until the run has --steps + (r - 1) * --extra-steps steps (fresh run, or --resume)
  2. validate_surrogate.py on the validation cases, with --sweep of the --direction-params
     -> <run>/pipeline/round_<r>/validation/
  3. effect_study.py at --t-eval -> <run>/pipeline/round_<r>/effect_study/
  4. acceptance: every --require criterion of the validation passed (not evaluated counts as passed only
     with --allow-unevaluated), and no surrogate trend of a --direction-params parameter has the opposite
     sign of the MOOSE trend for the --direction-metrics
If the round fails and r < --max-rounds, the next round continues training. After the last round (passed or
not), Qwen reads the final validation (--qwen final) and, with --explore-axes and --goal-file, explore_agent.py
runs on the final model. pipeline_report.md collects every round.

Run from param_diffusion/ (rerun the same command to continue after an interruption; finished stages are kept):
python pipeline.py --data ../data --run runs/basev3
python pipeline.py --data ../data --run runs/basev3 --steps 60000 --extra-steps 40000 --max-rounds 3 --t-eval 10000 \\
    --explore-axes POT_LEFT Noise --goal-file ../goals/uniform_growth.json
python pipeline.py --data ../data --run runs/basev3 --train-args "--batch-size 32 --morph-weight 0.1"

Outputs in <run>/pipeline/: state.json (progress), pipeline_report.md, round_<r>/{validation,effect_study},
logs/<stage>.log (full output of every step), explore/ (if requested). The training run itself is <run>.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="../data")
    p.add_argument("--run", default="runs/basev3", help="training output folder")
    p.add_argument("--steps", type=int, default=60000, help="training steps of round 1")
    p.add_argument("--extra-steps", type=int, default=40000, help="steps added in every further round")
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--train-args", default="", help="extra train.py arguments, the same in every round (quoted)")
    # validation and effect study
    p.add_argument("--samples", type=int, default=8, help="validate_surrogate.py --samples")
    p.add_argument("--max-times", type=int, default=10, help="validate_surrogate.py --max-times")
    p.add_argument("--t-eval", type=float, default=10000, help="effect_study.py analysis time")
    p.add_argument("--effect-args", default="", help="extra effect_study.py arguments (quoted)")
    p.add_argument("--validate-args", default="", help="extra validate_surrogate.py arguments (quoted)")
    # acceptance
    p.add_argument("--require", nargs="*",
                   default=["class_agreement", "coverage_front_mean", "front_monotonic", "sweep_direction"],
                   help="validation criteria that must pass")
    p.add_argument("--allow-unevaluated", action="store_true",
                   help="count a required criterion that could not be evaluated as passed")
    p.add_argument("--direction-params", nargs="*", default=["POT_LEFT", "Noise"],
                   help="parameters whose surrogate trend must not oppose the MOOSE trend")
    p.add_argument("--direction-metrics", nargs="*", default=["front_mean", "amplitude", "p_nonuniform"])
    # Qwen and exploration
    p.add_argument("--qwen", choices=["final", "all", "none"], default="final",
                   help="Qwen reading of the validation: last round only, every round, or never")
    p.add_argument("--qwen-model", default="qwen3-vl:30b-a3b-instruct")
    p.add_argument("--explore-axes", nargs="*", help="run explore_agent.py on these axes after the last round")
    p.add_argument("--goal-file", help="explore_agent.py goal file")
    p.add_argument("--explore-args", default="", help="extra explore_agent.py arguments (quoted)")
    p.add_argument("--explore-anyway", action="store_true", help="explore even if no round passed")
    a = p.parse_args(argv)
    if a.explore_axes and not a.goal_file:
        p.error("--explore-axes needs --goal-file")
    return a


# ---------------------------------------------------------------- helpers

class Pipeline:
    def __init__(self, a):
        self.a = a
        self.root = os.path.join(a.run, "pipeline")
        os.makedirs(os.path.join(self.root, "logs"), exist_ok=True)
        self.state_path = os.path.join(self.root, "state.json")
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else \
            {"started": datetime.datetime.now().isoformat(timespec="seconds"), "rounds": {}, "done": {}}

    def save(self):
        with open(self.state_path, "w") as f:
            json.dump(self.state, f, indent=2)

    def call(self, stage, script, args):
        """Run one step with this Python, streaming its output to the console and to logs/<stage>.log."""
        cmd = [sys.executable, os.path.join(HERE, script)] + [str(x) for x in args]
        log = os.path.join(self.root, "logs", f"{stage}.log")
        print(f"\n=== {stage}: {' '.join(shlex.quote(c) for c in cmd)}\n    log: {log}", flush=True)
        with open(log, "a") as f:
            f.write(f"\n# {datetime.datetime.now().isoformat(timespec='seconds')} {' '.join(cmd)}\n")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                f.write(line)
            code = proc.wait()
        if code != 0:
            self.save()
            raise SystemExit(f"{stage} failed (exit {code}); see {log}. Fix it and rerun the same command to continue.")

    def trained_steps(self):
        path = os.path.join(self.a.run, "metrics_train.csv")
        if not os.path.exists(path):
            return 0
        with open(path) as f:
            rows = list(csv.DictReader(f))
        return int(rows[-1]["step"]) if rows else 0

    def has_checkpoint(self):
        return os.path.exists(os.path.join(self.a.run, "checkpoints", "last.pt"))

    # ------------------------------------------------ stages

    def train(self, r):
        target = self.a.steps + (r - 1) * self.a.extra_steps
        done = self.trained_steps()
        if done >= target and os.path.isdir(os.path.join(self.a.run, "best_model")):
            print(f"round {r}: training already at step {done} >= {target}; skipped")
            return target
        args = ["--data", self.a.data, "--output", self.a.run, "--steps", target] + shlex.split(self.a.train_args)
        if self.has_checkpoint():
            args.append("--resume")
        self.call(f"r{r}_train", "train.py", args)
        return target

    def validate(self, r, out):
        if not os.path.exists(os.path.join(out, "summary.json")):
            args = ["--run", self.a.run, "--data", self.a.data, "--samples", self.a.samples, "--max-times",
                    self.a.max_times, "--output", out, "--no-qwen"]
            if self.a.direction_params:
                args += ["--sweep"] + self.a.direction_params
            self.call(f"r{r}_validate", "validate_surrogate.py", args + shlex.split(self.a.validate_args))
        with open(os.path.join(out, "summary.json")) as f:
            return json.load(f)

    def effect(self, r, out):
        if not os.path.exists(os.path.join(out, "summary.json")):
            args = ["--run", self.a.run, "--data", self.a.data, "--t-eval", self.a.t_eval, "--output", out]
            self.call(f"r{r}_effect", "effect_study.py", args + shlex.split(self.a.effect_args))
        with open(os.path.join(out, "summary.json")) as f:
            return json.load(f)

    def qwen_validation(self, r, out):
        if os.path.exists(os.path.join(out, "qwen", "reading_checks.json")):
            return
        self.call(f"r{r}_qwen", "validate_surrogate.py",
                  ["--run", self.a.run, "--output", out, "--qwen-only", "--qwen-model", self.a.qwen_model])

    def decide(self, val, eff):
        """Pass/fail of a round with the reasons."""
        reasons, crit = [], val["criteria"]
        for name in self.a.require:
            c = crit.get(name)
            if c is None:
                reasons.append(f"{name}: not computed")
            elif c["passed"] is None:
                if not self.a.allow_unevaluated:
                    reasons.append(f"{name}: not evaluated")
            elif not c["passed"]:
                reasons.append(f"{name} = {c['value']:.3f} (needs {c['threshold']})")
        dvs = eff.get("data_vs_surrogate", {})
        for prm in self.a.direction_params:
            for m in self.a.direction_metrics:
                v = dvs.get(prm, {}).get(m)
                if v and v.get("same_sign") is False:
                    reasons.append(f"{prm} -> {m}: surrogate trend {v['surrogate_spearman']:+.2f}, "
                                   f"MOOSE {v['moose_spearman']:+.2f} (opposite)")
        return not reasons, reasons

    # ------------------------------------------------ main loop

    def run(self):
        a, passed_round, last = self.a, None, None
        for r in range(1, a.max_rounds + 1):
            key = str(r)
            rnd = self.state["rounds"].get(key, {})
            if rnd.get("decided"):
                last = r
                if rnd["passed"]:
                    passed_round = r
                    break
                continue
            rdir = os.path.join(self.root, f"round_{r}")
            rnd["target_steps"] = self.train(r)
            val = self.validate(r, os.path.join(rdir, "validation"))
            eff = self.effect(r, os.path.join(rdir, "effect_study"))
            ok, reasons = self.decide(val, eff)
            rnd.update({"decided": True, "passed": ok, "reasons": reasons, "dir": rdir,
                        "criteria": {k: v for k, v in val["criteria"].items()},
                        "trusted_time_fraction": val.get("trusted_time_fraction"),
                        "image_metrics": val.get("image_metrics"),
                        "sobol_ranking": eff.get("ranking", {}),
                        "directions": {p: eff.get("data_vs_surrogate", {}).get(p, {}) for p in a.direction_params},
                        "finished": datetime.datetime.now().isoformat(timespec="seconds")})
            self.state["rounds"][key] = rnd
            self.save()
            if a.qwen == "all":
                self.qwen_validation(r, os.path.join(rdir, "validation"))
            print(f"\n=== round {r}: {'PASSED' if ok else 'not passed'}" + "".join(f"\n    - {x}" for x in reasons))
            last = r
            if ok:
                passed_round = r
                break
            self.write_report(passed_round, last)
        if last is None:
            raise SystemExit("no round was run")

        final_dir = os.path.join(self.root, f"round_{last}")
        if a.qwen in ("final", "all") and not self.state["done"].get("qwen"):
            self.qwen_validation(last, os.path.join(final_dir, "validation"))
            self.state["done"]["qwen"] = True
            self.save()
        if a.explore_axes and not self.state["done"].get("explore"):
            if passed_round or a.explore_anyway:
                out = os.path.join(self.root, "explore")
                self.call("explore", "explore_agent.py",
                          ["--run", a.run, "--data", a.data, "--axes"] + a.explore_axes +
                          ["--goal-file", a.goal_file, "--t-eval", a.t_eval, "--qwen-model", a.qwen_model,
                           "--write-moose-inputs", "--output", out] + shlex.split(a.explore_args))
                self.state["done"]["explore"] = out
                self.save()
            else:
                print("no round passed: exploration skipped (use --explore-anyway to run it on the last model)")
        self.write_report(passed_round, last)
        print(f"\npipeline report: {os.path.join(self.root, 'pipeline_report.md')}")

    # ------------------------------------------------ report

    def write_report(self, passed_round, last):
        a, rounds = self.a, self.state["rounds"]
        L = [f"# Surrogate pipeline: {os.path.basename(os.path.normpath(a.run))}", "",
             f"Data: {a.data}; started {self.state['started']}; acceptance: {', '.join(a.require)} passed, and no "
             f"opposite trend of {', '.join(a.direction_params)} on {', '.join(a.direction_metrics)}.", ""]
        if passed_round:
            L += [f"**Result: round {passed_round} passed.** best_model of {a.run} is the accepted surrogate.", ""]
        elif last and rounds.get(str(last), {}).get("decided"):
            L += [f"**Result: no round passed in {last} of {a.max_rounds}.** Conclusions from this surrogate need MOOSE "
                  f"checks; see the reasons below.", ""]
        names = sorted({n for r in rounds.values() for n in r.get("criteria", {})})
        if rounds:
            L += ["## Rounds", "", "| criterion | " + " | ".join(f"round {k}" for k in sorted(rounds, key=int)) + " |",
                  "|---|" + "---|" * len(rounds)]
            L.append("| training steps | " + " | ".join(str(rounds[k].get("target_steps")) for k in sorted(rounds, key=int)) + " |")
            for n in names:
                cells = []
                for k in sorted(rounds, key=int):
                    c = rounds[k].get("criteria", {}).get(n)
                    cells.append("n/a" if not c or c["value"] is None else
                                 f"{c['value']:.3f} {'ok' if c['passed'] else 'FAIL'}")
                L.append(f"| {n} | " + " | ".join(cells) + " |")
            L.append("| trusted time fraction | " + " | ".join(
                "n/a" if rounds[k].get("trusted_time_fraction") is None else f"{rounds[k]['trusted_time_fraction']:.0%}"
                for k in sorted(rounds, key=int)) + " |")
            L.append("| passed | " + " | ".join(str(rounds[k].get("passed")) for k in sorted(rounds, key=int)) + " |")
            L += [""]
            for k in sorted(rounds, key=int):
                r = rounds[k]
                rel = os.path.relpath(r["dir"], self.root)
                L += [f"### Round {k}", "",
                      f"Reports: [validation]({rel}/validation/report.md), [effect study]({rel}/effect_study/report.md)", ""]
                if r.get("reasons"):
                    L += ["Not passed because:"] + [f"- {x}" for x in r["reasons"]] + [""]
                dirs = r.get("directions", {})
                rows = [f"| {p} | {m} | {v.get('surrogate_spearman', float('nan')):+.2f} | "
                        f"{'n/a' if v.get('moose_spearman') is None else format(v['moose_spearman'], '+.2f')} | {v.get('same_sign')} |"
                        for p, mv in dirs.items() for m, v in mv.items() if m in a.direction_metrics]
                if rows:
                    L += ["| parameter | metric | surrogate trend | MOOSE trend | same sign |", "|---|---|---|---|---|"] + rows + [""]
                if r.get("sobol_ranking"):
                    L += ["Most influential (Sobol ST): " + "; ".join(
                        f"{m}: {' > '.join(v)}" for m, v in r["sobol_ranking"].items() if m in a.direction_metrics), ""]
        if last:
            q = os.path.join(f"round_{last}", "validation", "qwen", "reading_checks.json")
            if os.path.exists(os.path.join(self.root, q)):
                L += [f"Qwen reading of the final validation: [{q}]({q}) (its verdict is in the validation report).", ""]
        if self.state["done"].get("explore"):
            L += ["## Exploration", "", "[explore/report.md](explore/report.md): Qwen-planned exploration on the final "
                  "model; MOOSE inputs for its candidates are in explore/moose_inputs/.", ""]
        L += ["## Next steps", "",
              "- Run the MOOSE candidates (explore/moose_inputs/) before reporting a physical result.",
              "- If no round passed: check the reasons; continue training with a larger --max-rounds, or change the "
              "training (e.g. --train-args \"--morph-weight 0.1\") in a new --run.", ""]
        with open(os.path.join(self.root, "pipeline_report.md"), "w") as f:
            f.write("\n".join(L) + "\n")


def main(argv=None):
    Pipeline(parse_args(argv)).run()


if __name__ == "__main__":
    main()
