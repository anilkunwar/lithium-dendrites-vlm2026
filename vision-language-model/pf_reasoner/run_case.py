#!/usr/bin/env python3
"""PF-Reasoner: Qwen reads one phase-field case like a scientist, and code checks every step.

Stages (--stages, default all):
  observe    Qwen3-VL (instruct, no thinking) watches the eta frames and reports grounded events (frame + point);
             code verifies each event on the npy fields (observer.py).
  theorize   a Qwen thinking model measures with probes (tool calls) and proposes at least two rival mechanisms per
             event, each with a test that code runs (theorist.py). --samples K repeats this K times and reports how
             often the samples agree (self-consistency).
  critique   a fast Qwen call reviews the ledger; a "revise" with a high-severity issue sends the theorist back for
             --revise-rounds more rounds (critic.py).
  forecast   prediction before observation: the front at the next frame from the frames so far (blind_tests.py).
  hidden     from eta alone, where are c lowest and the field strongest? Checked on the npy fields.

Input: data/<case>/npy_files/<time>.npy and params.json from step0_make_dataset_from_exodus.py, or only the step0
JPGs (--source jpg; eta decoded from the colors, c and pot relative to each frame). Output in --output
(default <case>/pf_reasoner/<stamp>): report.md, overlay.png, forecast.png, events.json, theory_*.json,
critique*.json, blind.json, probes.json (every measurement, M ids), transcript.jsonl (all Qwen exchanges with
their thinking). Rerunning with the same --output reuses finished stages (--overwrite redoes them).

python run_case.py --case ../data/case_001
python run_case.py --case ../data/case_001 --reason-model qwen3:32b --no-theorist-images --samples 3
python run_case.py --case ../data/case_001 --stages observe theorize --lang Chinese
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import urllib.error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from blind_tests import forecast, hidden_fields
from critic import review
from fields import DEFAULT_TEMPLATE, Case
from observer import Observation, observe, verify
from probes import Lab
from qwen_client import OllamaError, add_args, from_args
from theorist import Theory, agreement, judge, standing, theorize

STAGES = ("observe", "theorize", "critique", "forecast", "hidden")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True, help="data/<case> folder with npy_files/ and params.json")
    p.add_argument("--output", help="default: <case>/pf_reasoner/<stamp>")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    p.add_argument("--overwrite", action="store_true", help="redo stages whose results exist in --output")
    # models
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--num-ctx", type=int, default=65536)
    p.add_argument("--vision-model", default="qwen3-vl:30b-a3b-instruct", help="observer (instruct build)")
    p.add_argument("--reason-model", default="qwen3-vl:30b-a3b-thinking",
                   help="theorist and blind tests (thinking build; a text-only model needs --no-theorist-images "
                        "and cannot run forecast/hidden)")
    p.add_argument("--critic-model", help="default: --vision-model")
    p.add_argument("--no-think", action="store_true", help="theorist and blind tests without thinking")
    p.add_argument("--no-theorist-images", action="store_true", help="send the theorist text only")
    p.add_argument("--lang", default="English", help="language of Qwen's text fields")
    # analysis
    p.add_argument("--frames", type=int, default=8, help="frames shown to Qwen, spread over the run")
    p.add_argument("--samples", type=int, default=1, help="theorist samples for self-consistency (seeds 0..K-1)")
    p.add_argument("--revise-rounds", type=int, default=1)
    p.add_argument("--max-calls", type=int, default=40, help="probe calls per theorist session")
    p.add_argument("--max-events", type=int, default=6,
                   help="events the theorist must explain with rival hypotheses (verified and most confident first)")
    p.add_argument("--forecast-at", type=float, nargs="+", default=[0.5, 0.75],
                   help="cuts as fractions of the shown frames")
    p.add_argument("--band-um", type=float, default=20.0, help="hidden-field test: electrolyte band near the deposit")
    p.add_argument("--tip-prominence", type=float, default=3.0, help="um a local front maximum must stand out to be a tip")
    p.add_argument("--ahead-um", type=float, default=5.0, help="distance ahead of the interface where c and E are read")
    p.add_argument("--tol-um", type=float, default=8.0, help="event position tolerance")
    p.add_argument("--domain-um", type=float, nargs=2, help="domain size Lx Ly (default: mesh of --template)")
    p.add_argument("--template", default=DEFAULT_TEMPLATE, help="MOOSE template for constants and mesh size")
    p.add_argument("--source", choices=["auto", "npy", "jpg"], default="auto",
                   help="npy fields (absolute) or the step0 JPGs (eta decoded, c and pot relative); auto: npy if present")
    p.add_argument("--jpg-size", type=int, default=256, help="grid size the JPGs are decoded to")
    add_args(p)
    a = p.parse_args(argv)
    a.critic_model = a.critic_model or a.vision_model
    if not a.output:
        a.output = os.path.join(a.case, "pf_reasoner", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    return a


class Run:
    def __init__(self, a):
        self.a = a
        os.makedirs(a.output, exist_ok=True)
        self.case = Case(a.case, a.template, a.domain_um, source=a.source, jpg_size=a.jpg_size)
        self.lab = Lab(self.case, a.tip_prominence, a.ahead_um)
        if os.path.exists(self.path("probes.json")) and not a.overwrite:
            self.lab.log = json.load(open(self.path("probes.json")))
        self.qwen = from_args(a, self.path("transcript.jsonl"))
        self.shown = self.case.pick_frames(a.frames)
        self.think = not a.no_think

    def path(self, name):
        return os.path.join(self.a.output, name)

    def load(self, name):
        p = self.path(name)
        return json.load(open(p)) if os.path.exists(p) and not self.a.overwrite else None

    def save(self, obj, name):
        with open(self.path(name), "w") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        with open(self.path("probes.json"), "w") as f:
            json.dump(self.lab.log, f, indent=1, ensure_ascii=False)

    def code_call(self, name, args):
        found = self.lab.find(name, args, source="code")
        return found[0] if found else self.lab.call(name, args, source="code")

    # ------------------------------------------------------------ stages
    def artifacts(self):
        return {i: self.code_call("artifact_check", {"frame": i}) for i in self.shown}

    def observe(self):
        d = self.load("events.json")
        if d is None:
            obs = observe(self.qwen, self.case, self.a.vision_model, self.shown, self.a.lang)
            if obs is None:
                raise RuntimeError("the observer gave no valid answer (see transcript.jsonl)")
            d = {"observation": obs.model_dump(), "events": verify(self.case, self.lab, obs, self.shown, self.a.tol_um)}
            self.save(d, "events.json")
        return d

    def theorize(self, events):
        a = self.a
        out = []
        for s in range(a.samples):
            name = f"theory_s{s}.json"
            d = self.load(name)
            if d is None:
                tag = f"theorist_s{s}"
                ans, thoughts, focus = theorize(self.qwen, self.case, self.lab, a.reason_model, events, self.shown,
                                            think=self.think, images=not a.no_theorist_images, lang=a.lang,
                                            seed=s, max_events=a.max_events,
                                            max_calls=a.max_calls, tag=tag)
                if ans is None:
                    print(f"[WARN] theorist sample {s}: {self.qwen.last_failure}")
                    continue
                rows = judge(self.lab, ans, tag)
                d = {"theory": ans.model_dump(), "ledger": rows, "standing": standing(rows), "thinking": thoughts, "focus_events": focus}
                self.save(d, name)
            out.append(d)
        return out

    def critique(self, theory, events, artifacts):
        a = self.a
        rounds = []
        for r in range(a.revise_rounds + 1):
            name = "critique.json" if r == 0 else f"critique_r{r}.json"
            c = self.load(name)
            if c is None:
                ans, problems = review(self.qwen, a.critic_model, theory["ledger"], self.lab,
                                       theory["theory"]["summary"], {i: v["result"].get("flags") for i, v in artifacts.items()},
                                       a.lang)
                c = {"review": ans.model_dump() if ans else None, "problems": problems}
                self.save(c, name)
            rounds.append(c)
            rv = c["review"]
            high = rv and rv["verdict"] == "revise" and any(i["severity"] == "high" for i in rv["issues"])
            if not high or r == a.revise_rounds:
                break
            name = f"theory_s0_r{r + 1}.json"
            d = self.load(name)
            if d is None:
                tag = f"theorist_s0_r{r + 1}"
                extra = ("A reviewer found these problems in your previous analysis; fix them (new hypotheses and "
                         "tests are allowed, refuted ones must not be restated as true):\n"
                         + json.dumps(rv["issues"], ensure_ascii=False) + "\nPrevious hypotheses with code verdicts:\n"
                         + json.dumps([{k: h[k] for k in ("id", "event_ids", "mechanism", "statement", "verdict")}
                                       for h in theory["ledger"]], ensure_ascii=False))
                ans, thoughts, focus = theorize(self.qwen, self.case, self.lab, a.reason_model, events, self.shown,
                                            think=self.think, images=not a.no_theorist_images, lang=a.lang,
                                            extra=extra, max_calls=a.max_calls, tag=tag, max_events=a.max_events)
                if ans is None:
                    print(f"[WARN] revision: {self.qwen.last_failure}; keeping the previous theory")
                    break
                rows = judge(self.lab, ans, tag)
                d = {"theory": ans.model_dump(), "ledger": rows, "standing": standing(rows), "thinking": thoughts, "focus_events": focus,
                     "revision_of": "theory_s0.json" if r == 0 else f"theory_s0_r{r}.json"}
                self.save(d, name)
            theory = d
        return theory, rounds

    def blind(self, stages):
        d = self.load("blind.json") or {}
        a = self.a
        if "forecast" in stages and "forecast" not in d:
            d["forecast"] = forecast(self.qwen, self.case, a.reason_model, self.shown, a.forecast_at, think=self.think,
                                     lang=a.lang, prominence_um=a.tip_prominence)
            self.save(d, "blind.json")
        if "hidden" in stages and "hidden" not in d:
            d["hidden"] = hidden_fields(self.qwen, self.case, self.lab, a.reason_model, self.shown[-1], a.band_um,
                                        think=self.think, lang=a.lang)
            self.save(d, "blind.json")
        return d

    # ------------------------------------------------------------ figures and report
    def overlay(self, events):
        colors = {"verified": "lime", "partial": "yellow", "refuted": "red", "unverifiable": "white"}
        n = len(self.shown)
        cols = min(4, n)
        rows = -(-n // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
        for k, i in enumerate(self.shown):
            marks = [(e["x"], e["y"], e["id"], colors[e["status"]]) for e in events if e["frame_used"] == i]
            ax = axes[k // cols, k % cols]
            ax.imshow(Image.open(io.BytesIO(self.case.render(i, "eta", size=384, marks=marks))))
            ax.set_title(f"frame {i}, t = {self.case.times[i]:.4g} ms", fontsize=9)
        for ax in axes.flat:
            ax.set_xticks([]), ax.set_yticks([])
        fig.suptitle("events: green verified, yellow partial, red refuted, white unverifiable", fontsize=10)
        fig.tight_layout()
        fig.savefig(self.path("overlay.png"), dpi=110)
        plt.close(fig)

    def forecast_plot(self, fc):
        fc = [f for f in fc if "error" not in f]
        if not fc:
            return
        fig, axes = plt.subplots(1, len(fc), figsize=(4.2 * len(fc), 4.2), squeeze=False)
        Lx, Ly = self.case.domain_um
        ys = [(1 - (j + 0.5) / len(f0["front_true_um"])) * Ly for f0 in fc[:1] for j in range(len(f0["front_true_um"]))]
        for ax, f in zip(axes[0], fc):
            ax.imshow(self.case.frame(f["target_frame"])["eta"], origin="lower", extent=[0, Lx, 0, Ly], cmap="viridis",
                      vmin=0, vmax=1)
            ax.plot(f["front_true_um"], ys, "wo", ms=5, label="simulation")
            ax.plot(f["front_pred_um"], ys, "rx", ms=8, mew=2, label="Qwen")
            ax.set_title(f"t = {f['t_target']:.4g} ms, MAE {f['mae_um']:.1f} um\n(persistence {f['mae_persistence_um']:.1f}, "
                         f"linear {f['mae_linear_um']:.1f})", fontsize=9)
            ax.set_xlabel("x (um)")
        axes[0, 0].set_ylabel("y (um)")
        axes[0, 0].legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(self.path("forecast.png"), dpi=110)
        plt.close(fig)

    def report(self, art, ev, theories, theory, crit, blind):
        a, c = self.a, self.case
        L = [f"# PF-Reasoner: {c.name}", "",
             f"Models: observer `{a.vision_model}`, theorist `{a.reason_model}` (thinking {'on' if self.think else 'off'}), "
             f"critic `{a.critic_model}`. Frames shown: {self.shown} of 0..{len(c) - 1}. Domain {c.domain_um[0]:g} x "
             f"{c.domain_um[1]:g} um, grid {c.shape[1]} x {c.shape[0]}, data: {c.source}"
             + ("" if c.absolute else " (c and pot relative to each frame; absolute checks skipped)") + ".", "",
             "Verdicts below come from code on the npy fields; Qwen's text is a draft explanation. Every number "
             "cited as M.. is in probes.json.", "", "## Artefact checks", "",
             "| frame | t (ms) | c max | c in metal | diffuse fraction | flags |", "|---|---|---|---|---|---|"]
        for i, rec in art.items():
            r = rec["result"]
            L.append(f"| {i} | {c.times[int(i)]:.4g} | {r.get('c_max')} | {r.get('c_mean_in_metal')} | "
                     f"{r.get('diffuse_fraction')} | {', '.join(r.get('flags', [])) or '-'} |")
        if ev:
            L += ["", "## Events (observer, checked by code)", "", "![overlay](overlay.png)", "",
                  "| id | type | frame | x, y (um) | conf. | status | code |", "|---|---|---|---|---|---|---|"]
            for e in ev["events"]:
                L.append(f"| {e['id']} | {e['type']} | {e['frame_used']} | {e['x_um']:.0f}, {e['y_um']:.0f} | "
                         f"{e['confidence']} | {e['status']} | {e['reason']} |")
            n_center = sum(e.get("at_center", False) for e in ev["events"])
            if n_center:
                L += ["", f"{n_center} of {len(ev['events'])} event points are at the image center (likely not located)."]
            L += ["", f"Observer narrative: {ev['observation']['narrative']}"]
        if theory:
            L += ["", "## Hypotheses and tests", "",
                  "| id | events | mechanism | test | measured | verdict | stated before measuring |",
                  "|---|---|---|---|---|---|---|"]
            for h in theory["ledger"]:
                t, tr = h["test"], h["test_result"]
                rhs = f"[{t['low']}, {t['high']}]" if t["op"] == "between" else tr.get("rhs")
                L.append(f"| {h['id']} | {', '.join(h['event_ids'])} | {h['mechanism']} | `{t['probe']}.{t['key']}` "
                         f"{t['op']} {rhs} | {tr.get('lhs')} ({tr.get('lhs_id')}) | **{h['verdict']}** | "
                         f"{'yes' if h['preregistered'] else 'no'} |")
            if ev and theory.get("focus_events"):
                rest = [e["id"] for e in ev["events"] if e["status"] != "refuted" and e["id"] not in theory["focus_events"]]
                L += ["", f"Events the theorist had to explain: {', '.join(theory['focus_events'])}"
                      + (f"; not analysed (beyond --max-events): {', '.join(rest)}" if rest else "")]
            L += ["", "Per event (mechanisms by test outcome):", ""]
            for e, s in theory["standing"].items():
                L.append(f"- {e}: supported {s['supported'] or '-'}; refuted {s['refuted'] or '-'}; "
                         f"untestable {s['untestable'] or '-'}")
            if len(theories) > 1:
                L += ["", f"Self-consistency over {len(theories)} theorist samples:", ""]
                for e, g in agreement([t["standing"] for t in theories]).items():
                    L.append(f"- {e}: majority supported {g['majority_supported'] or '-'}, agreement {g['agreement']:.2f}")
            th = theory["theory"]
            L += ["", "## Theorist summary (draft)", "", th["summary"], "", "Open questions:", ""]
            L += [f"- {q}" for q in th["open_questions"]]
            if theory.get("revision_of"):
                L += ["", f"(revised after review; previous: {theory['revision_of']})"]
        for k, cr in enumerate(crit):
            rv = cr["review"]
            if not rv:
                continue
            L += ["", f"## Review {k + 1}: {rv['verdict']}", "", f"Weakest claim: {rv['weakest']}", ""]
            L += [f"- [{i['severity']}] {i['target']} {i['kind']}: {i['explanation']} ({', '.join(i['cites'])})"
                  for i in rv["issues"]]
            if cr["problems"]:
                L += ["", f"Reviewer citation problems: {cr['problems']}"]
        fc = [f for f in blind.get("forecast", []) if "error" not in f]
        if fc:
            L += ["", "## Prediction before observation", "", "![forecast](forecast.png)", "",
                  "| target frame | MAE (um) | persistence | linear | skill vs persistence | skill vs linear | tips pred/true | class pred/true |",
                  "|---|---|---|---|---|---|---|---|"]
            for f in fc:
                fmt = lambda x: f"{x:.2f}" if x is not None else "-"
                L.append(f"| {f['target_frame']} | {f['mae_um']:.2f} | {f['mae_persistence_um']:.2f} | "
                         f"{f['mae_linear_um']:.2f} | {fmt(f['skill_vs_persistence'])} | {fmt(f['skill_vs_linear'])} | "
                         f"{f['n_tips_pred']}/{f['n_tips_true']} | {f['class_pred']}/{f['class_true']} |")
        h = blind.get("hidden")
        if h and "error" not in h:
            L += ["", "## Hidden fields (eta only)", "",
                  f"Frame {h['frame']}; score = percentile among electrolyte pixels within {h['band_um']:g} um of the "
                  "interface (1 = the extreme, 0.5 = chance).", "",
                  "| guess | c score | E score | eta at point |", "|---|---|---|---|"]
            for k in ("lowest_c", "strongest_field", "baseline_lead_tip"):
                if k in h:
                    L.append(f"| {k} | {h[k]['c_score']:.2f} | {h[k]['E_score']:.2f} | {h[k]['eta_at_point']:.2f} |")
            L += ["", f"Qwen's reasoning: {h['reasoning']}"]
        L += ["", "## Caveats", "",
              "- One case: mechanisms are tested within this run only; cross-case laws need more cases.",
              "- Theory probes (sand_time, mullins_sekerka) are order-of-magnitude references, see their notes.",
              "- Event points come from images; code tolerance --tol-um decides what counts as near.",
              "- Thinking text (transcript.jsonl, theory_*.json) is not evidence."]
        with open(self.path("report.md"), "w") as f:
            f.write("\n".join(L) + "\n")


def main(argv=None):
    a = parse_args(argv)
    run = Run(a)
    need = set()
    if {"observe", "critique"} & set(a.stages):
        need |= {a.vision_model, a.critic_model}
    if {"theorize", "critique", "forecast", "hidden"} & set(a.stages):
        need.add(a.reason_model)
    if need:
        run.qwen.check_models(need)
    art = run.artifacts()
    ev = theory = None
    theories, crit, blind = [], [], {}
    try:
        if "observe" in a.stages or run.load("events.json"):
            ev = run.observe()
            run.overlay(ev["events"])
        if "theorize" in a.stages:
            if ev is None:
                raise SystemExit("theorize needs the observe stage (events.json)")
            theories = run.theorize(ev["events"])
            theory = theories[0] if theories else None
        if "critique" in a.stages and theory:
            theory, crit = run.critique(theory, ev["events"], art)
        if {"forecast", "hidden"} & set(a.stages):
            blind = run.blind(a.stages)
            run.forecast_plot(blind.get("forecast", []))
    except (urllib.error.URLError, TimeoutError, OllamaError) as e:
        print(f"[WARN] Ollama request failed ({e}); finished stages are saved, rerun with --output {a.output}")
    finally:
        run.save({"args": vars(a), "shown": run.shown}, "run.json")
        run.report(art, ev, theories, theory, crit, blind)
        print(f"[OK] {run.path('report.md')}")


if __name__ == "__main__":
    main()
