#!/usr/bin/env python3
"""Counterfactual experiments: Qwen designs MOOSE runs that would separate two explanations of a case, states the
outcome of each explanation in advance, and code judges the predictions after the runs (from their JPGs).

propose   Qwen (thinking, images) looks at the case's eta frames (from the step0 JPGs; code-detected tips are
          marked), may measure with the probes, and submits experiments. Each experiment has a hypothesis and a
          rival, one intervention, an evaluation time, and predictions of both on quantities that code measures; at
          least one prediction must differ between them. Code checks the interventions and writes, per experiment,
          <case>_cfNN.i and <case>_cfNN.json next to each other (as generate_moose_simulation_files.py does), plus
          plan.json with the predictions as stated before any run. Nothing is run.
evaluate  after the runs are converted with step0 (data/<case>_cfNN/), code measures the original and the
          counterfactual at the evaluation time and checks every prediction. Optionally Qwen (vision) reads the
          side-by-side frames and the verdicts and drafts what was learned.

Interventions (everything else is the original case, including the frozen noise field unless changed):
  seed_bumps         Gaussian bumps (amplitude > 0) or grooves (< 0) on the initial electrode surface at given y
  new_noise_seed     the same parameters with another realization of the noise field xi
  param_change       one sampled parameter (POT_LEFT, Noise, sigma, width_elements) set to a new value inside the
                     generator's range; kappa, W and L1o are recomputed as the generator does
  quiet_noise_strip  the reaction-rate noise switched off in a horizontal strip (|y - y0| < half width). This edits
                     the Butler-Volmer material with `extra_symbols = 'x y'` of ParsedMaterial; check that your MOOSE
                     version supports it before running.
The interventions change the experiment on purpose and are recorded in the case JSON; they are not used to make a
run converge.

Quantities: onset_time, front_mean_um, amplitude_um, length_ratio, n_tips, spacing_um, lead_tip_y_um (compared
with the original at the same time: greater / less / same within tolerance), tip_near_y (is_true / is_false: a tip
within --tip-tol-um of y_um), class (equals).

python counterfactual.py propose --case ../data/case_012 --n 3
python counterfactual.py propose --case ../data/case_012 --lawbook ../data/summary/laws/lawbook.json --moose-dir ../../phase-field-model/MooseProject/generated_inputs
python counterfactual.py evaluate --plan ../data/case_012/pf_reasoner/counterfactual/<stamp>/plan.json --data ../data
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import math
import os
import re
import urllib.error
from typing import List, Literal, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from features import measure
from fields import DEFAULT_TEMPLATE, Case, read_template
from probes import Lab
from qwen_client import OllamaError, add_args, b64, from_args, submit_tool

# As in phase-field-model/generate_moose_simulation_files.py (not imported: it creates folders on import).
PARAM_RANGES = {"POT_LEFT": (-0.45, -0.1), "Noise": (0.0, 0.9), "sigma": (0.3, 0.6), "width_elements": (5.0, 10.0)}
DX = 1.0e-6
BV_TO_AC_RATIO = 0.3
DH_MAX = 1.875
FILL = ("POT_LEFT", "Noise", "kappa", "W", "L1o")

Quantity = Literal["onset_time", "front_mean_um", "amplitude_um", "length_ratio", "n_tips", "spacing_um",
                   "lead_tip_y_um", "tip_near_y", "class"]


class Bump(BaseModel):
    model_config = ConfigDict(extra="forbid")
    y_um: float
    amplitude_um: float = Field(description="height of the bump (> 0) or depth of a groove (< 0), 1..15 um")
    width_um: float = Field(description="Gaussian width, 2..30 um")


class Intervention(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["seed_bumps", "new_noise_seed", "param_change", "quiet_noise_strip"]
    bumps: List[Bump] = Field(default_factory=list)
    param: Optional[Literal["POT_LEFT", "Noise", "sigma", "width_elements"]] = None
    value: Optional[float] = None
    strip_y_um: Optional[float] = None
    strip_half_width_um: Optional[float] = None


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quantity: Quantity
    relation: Literal["greater", "less", "same", "is_true", "is_false", "equals"]
    y_um: Optional[float] = Field(default=None, description="tip_near_y: the y position")
    value: Optional[str] = Field(default=None, description="class name for equals")
    tolerance: float = Field(default=0.1, description="relative tolerance for same (y positions: fraction of the height)")


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(max_length=8, description="X1, X2, ...")
    question: str = Field(max_length=300)
    hypothesis: str = Field(max_length=300)
    rival: str = Field(max_length=300)
    intervention: Intervention
    t_eval_ms: float = Field(description="time at which both runs are compared (<= the original's last time)")
    predictions: List[Prediction] = Field(max_length=8, description="outcome if the hypothesis is right")
    rival_predictions: List[Prediction] = Field(max_length=8, description="outcome if the rival is right")
    cites: List[str] = Field(default_factory=list, description="probe ids (M..) used")


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiments: List[Experiment] = Field(max_length=8)
    rationale: str = Field(max_length=1000)


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    learned: str = Field(max_length=1500)
    surprises: List[str] = Field(max_length=5)
    next_question: str = Field(max_length=400)


PROMPT = """You design counterfactual MOOSE experiments for a phase-field simulation of lithium electrodeposition.
Electrode at the left (initial surface at x = {x0:g} um), growth to the right, domain {Lx:g} x {Ly:g} um, time in
ms. The reaction rate is L2*(1 + Noise*xi), xi a frozen random field fixed by the seed. Images: eta (yellow = metal)
at the frames below; red circles mark tips found by code, white text = tip y in um.
{table}
Parameters: {params}
Tips at the last frame (code): {tips}
Morphology (code, per shown frame): {morph}
{laws}
Design {n} experiments, each separating a hypothesis about THIS case from a rival, e.g. "the leading finger grew
where it did because of the noise field" vs "it was selected by transport from any perturbation" (new_noise_seed:
does the finger move?), "spacing is set by the noise correlation, not by diffusion" (param_change of POT_LEFT: does
the spacing change?), "a perturbation larger than X um always becomes a finger" (seed_bumps), "this tip was seeded
locally" (quiet_noise_strip around it).
Allowed interventions: seed_bumps (1-4 bumps, |amplitude| 1-15 um, width 2-30 um, y inside the domain);
new_noise_seed; param_change ({ranges}; kappa, W, L1o are recomputed); quiet_noise_strip (y0 and half width 3-50 um;
needs Noise > 0). For each give t_eval_ms (<= {t_last:g}) and predictions of both the hypothesis and the rival on
quantities measured at t_eval and compared with the original run at the same time: onset_time, front_mean_um,
amplitude_um, length_ratio, n_tips, spacing_um, lead_tip_y_um (relations greater / less / same with a tolerance),
tip_near_y (is_true / is_false with y_um), class (equals uniform / transitional / dendritic). At least one
prediction of the hypothesis must contradict the rival on the same quantity. You may measure the original with
the probes first. Call submit_plan. Write text in {lang}."""


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("propose", "evaluate"):
        q = sub.add_parser(name)
        q.add_argument("--host", default="http://127.0.0.1:11434")
        q.add_argument("--timeout", type=int, default=900)
        q.add_argument("--num-ctx", type=int, default=65536)
        q.add_argument("--lang", default="English")
        q.add_argument("--jpg-size", type=int, default=256)
        q.add_argument("--domain-um", type=float, nargs=2)
        q.add_argument("--template", default=DEFAULT_TEMPLATE)
        q.add_argument("--tip-prominence", type=float, default=3.0)
        q.add_argument("--tip-tol-um", type=float, default=8.0)
        add_args(q)
    q = sub.choices["propose"]
    q.add_argument("--case", required=True)
    q.add_argument("--output", help="default: <case>/pf_reasoner/counterfactual/<stamp>")
    q.add_argument("--moose-dir", help="also write the .i / .json files here (e.g. MooseProject/generated_inputs)")
    q.add_argument("--n", type=int, default=3, help="number of experiments")
    q.add_argument("--frames", type=int, default=6)
    q.add_argument("--lawbook", help="law book of laws.py: accepted laws are offered as hypotheses to test")
    q.add_argument("--reason-model", default="qwen3-vl:30b-a3b-thinking")
    q.add_argument("--no-think", action="store_true")
    q.add_argument("--max-calls", type=int, default=25)
    q.add_argument("--seed", type=int, default=0, help="for new noise seeds")
    q = sub.choices["evaluate"]
    q.add_argument("--plan", required=True)
    q.add_argument("--data", default="../data", help="folder with the original and the converted counterfactual cases")
    q.add_argument("--vision-model", default="qwen3-vl:30b-a3b-instruct")
    q.add_argument("--no-qwen", action="store_true")
    return p.parse_args(argv)


# ---------------------------------------------------------------- MOOSE inputs

def derive(values, consts):
    """kappa, W and L1o from sigma, width_elements and POT_LEFT, as the case generator."""
    v = dict(values)
    delta = v["width_elements"] * DX
    v["interface_width_um"] = delta * 1e6
    v["kappa"], v["W"] = 3.0 * v["sigma"] * delta / 2.2, 13.2 * v["sigma"] / delta
    bv = consts["L2o"] * math.exp(consts["alpha"] * consts["Faraday"] * abs(v["POT_LEFT"]) / consts["RT"])
    v["L1o"] = bv * DH_MAX / (BV_TO_AC_RATIO * v["W"])
    return v


def electrode_x(text):
    m = re.search(r"\[\./eta_ic\].*?expression\s*=\s*'[^']*\(x-([0-9.eE+-]+)\)", text, re.S)
    if not m:
        raise ValueError("eta_ic expression with (x-X0) not found in the template")
    return float(m.group(1))


def build_input(template_text, params, name, iv, consts, rng_seed):
    """Text of the MOOSE input and the case JSON for one intervention."""
    v = {k: params[k] for k in params}
    record = {"kind": iv.kind}
    if iv.kind == "param_change":
        v[iv.param] = iv.value
        v = derive(v, consts)
        record.update(param=iv.param, value=iv.value)
    if iv.kind == "new_noise_seed":
        v["seed"] = int(hashlib.sha256(f"{name}:{rng_seed}".encode()).hexdigest(), 16) % (2 ** 31 - 2) + 1
        record["seed"] = v["seed"]
    text = template_text.replace("$SEED", str(int(v["seed"])))
    for k in FILL:
        text = text.replace(f"${k}", f"{v[k]:.6g}")
    text = text.replace("$CASE", name)
    if iv.kind == "seed_bumps":
        x0 = electrode_x(text)
        bump = " + ".join(f"({b.amplitude_um:.6g})*exp(-((y-({b.y_um:.6g}))/({b.width_um:.6g}))^2)" for b in iv.bumps)
        text, n = re.subn(r"(\[\./eta_ic\].*?expression\s*=\s*'[^']*?)\(x-" + re.escape(f"{x0:g}") + r"\)",
                          lambda m: m.group(1) + f"(x-{x0:g}-({bump}))", text, count=1, flags=re.S)
        if n != 1:
            raise ValueError("could not insert the bumps into eta_ic")
        record["bumps"] = [b.model_dump() for b in iv.bumps]
    if iv.kind == "quiet_noise_strip":
        y0, hw = iv.strip_y_um, iv.strip_half_width_um
        old = "L2*(1+A_noise*xi)"
        if old not in text:
            raise ValueError("Butler-Volmer expression L2*(1+A_noise*xi) not found in the template")
        text = text.replace(old, f"L2*(1+A_noise*xi*if(abs(y-({y0:.6g}))<{hw:.6g},0,1))", 1)
        text, n = re.subn(r"(\[\./Butlervolmer\]\s*\n)", r"\1    # counterfactual: noise off in a strip (ParsedMaterial "
                          r"extra_symbols)\n    extra_symbols = 'x y'\n", text, count=1)
        if n != 1:
            raise ValueError("Butlervolmer block not found")
        record.update(strip_y_um=y0, strip_half_width_um=hw)
    if "$" in text.replace("${fparse", ""):
        raise ValueError("unfilled placeholder left in the input")
    header = f"# counterfactual of {params.get('_case', '?')}: {json.dumps(record)}\n"
    return header + text, {**v, "counterfactual": record}


def check_plan(case, params, n, t_last):
    Ly = case.domain_um[1]

    def check(plan):
        bad = []
        if len(plan.experiments) != n:
            bad.append(f"give exactly {n} experiments")
        for x in plan.experiments:
            iv = x.intervention
            if iv.kind == "seed_bumps":
                if not 1 <= len(iv.bumps) <= 4:
                    bad.append(f"{x.id}: 1-4 bumps")
                for b in iv.bumps:
                    if not (0 <= b.y_um <= Ly and 1 <= abs(b.amplitude_um) <= 15 and 2 <= b.width_um <= 30):
                        bad.append(f"{x.id}: bump out of range {b.model_dump()}")
            elif iv.kind == "param_change":
                if iv.param is None or iv.value is None:
                    bad.append(f"{x.id}: param_change needs param and value")
                else:
                    lo, hi = PARAM_RANGES[iv.param]
                    if not lo <= iv.value <= hi:
                        bad.append(f"{x.id}: {iv.param} must be in [{lo}, {hi}]")
                    if iv.param not in params:
                        bad.append(f"{x.id}: the case has no {iv.param}")
                    elif abs(iv.value - params[iv.param]) < 1e-3 * (hi - lo):
                        bad.append(f"{x.id}: value equals the original")
            elif iv.kind == "quiet_noise_strip":
                if iv.strip_y_um is None or iv.strip_half_width_um is None:
                    bad.append(f"{x.id}: needs strip_y_um and strip_half_width_um")
                elif not (0 <= iv.strip_y_um <= Ly and 3 <= iv.strip_half_width_um <= 50):
                    bad.append(f"{x.id}: strip out of range")
                if not params.get("Noise"):
                    bad.append(f"{x.id}: Noise is 0 in this case")
            if not 0 < x.t_eval_ms <= t_last:
                bad.append(f"{x.id}: t_eval_ms must be in (0, {t_last:g}]")
            for p in x.predictions + x.rival_predictions:
                if p.quantity == "tip_near_y" and (p.y_um is None or p.relation not in ("is_true", "is_false")):
                    bad.append(f"{x.id}: tip_near_y needs y_um and is_true / is_false")
                if p.quantity == "class" and (p.relation != "equals" or p.value not in ("uniform", "transitional", "dendritic")):
                    bad.append(f"{x.id}: class needs equals and a class name")
                if p.quantity not in ("tip_near_y", "class") and p.relation not in ("greater", "less", "same"):
                    bad.append(f"{x.id}: {p.quantity} needs greater / less / same")
            hyp = {(p.quantity, p.y_um): (p.relation, p.value) for p in x.predictions}
            if not any(k in hyp and hyp[k] != (p.relation, p.value) for p in x.rival_predictions
                       for k in [(p.quantity, p.y_um)]):
                bad.append(f"{x.id}: no prediction of the hypothesis contradicts the rival on the same quantity")
        return bad
    return check


def propose(a):
    case = Case(a.case, a.template, a.domain_um, source="jpg", jpg_size=a.jpg_size)
    params = dict(case.params)
    need = {"POT_LEFT", "Noise", "sigma", "width_elements", "seed"} - set(params)
    if need:
        raise SystemExit(f"{case.name}/params.json lacks {sorted(need)}: counterfactuals need a case made by the "
                         "current generate_moose_simulation_files.py")
    out = a.output or os.path.join(case.dir, "pf_reasoner", "counterfactual", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    template_text = open(a.template).read()
    consts, _ = read_template(a.template)
    lab = Lab(case, a.tip_prominence)
    shown = case.pick_frames(a.frames)
    last = shown[-1]
    tips = case.tips(last, a.tip_prominence)
    imgs = []
    for i in shown:
        marks = [(*case.to_image(t["row"], t["x_um"] / case.dx), f"{t['y_um']:.0f}", "red") for t in case.tips(i, a.tip_prominence)]
        imgs.append(case.render(i, "eta", size=512, marks=marks))
    table = "\n".join(f"  image {k + 1}: frame {i}, t = {case.times[i]:.6g} ms" for k, i in enumerate(shown))
    morph = "; ".join(f"frame {i}: {measure(case, i, a.tip_prominence)['class']}" for i in shown)
    laws = ""
    if a.lawbook and os.path.exists(a.lawbook):
        book = [l for l in json.load(open(a.lawbook)) if (l.get("history") or [{"verdict": "accepted"}])[-1]["verdict"] == "accepted"]
        if book:
            laws = "Laws found across cases (law book); an experiment may test whether this case follows one:\n" + "\n".join(
                f"  {l['id']}: {l['target']} = {l['expression']} with {l['coefficients']}, valid for {l['validity']}: "
                f"{l['statement']}" for l in book) + "\n"
    prompt = PROMPT.format(x0=electrode_x(template_text), Lx=case.domain_um[0], Ly=case.domain_um[1], table=table,
                           params=json.dumps({k: v for k, v in params.items() if k != "seed"}),
                           tips=json.dumps([{"x_um": round(t["x_um"], 1), "y_um": round(t["y_um"], 1)} for t in tips]),
                           morph=morph, laws=laws, n=a.n, ranges=json.dumps(PARAM_RANGES), t_last=case.times[-1],
                           lang=a.lang)
    qwen = from_args(a, os.path.join(out, "transcript.jsonl"))
    qwen.check_models([a.reason_model])
    msgs = [{"role": "user", "content": prompt, "images": b64(imgs)}]
    plan, thoughts = qwen.session(a.reason_model, msgs, lab.tools() + [submit_tool("submit_plan", Plan, "Submit the experiments.")],
                                  lambda n, args: lab.call(n, args, source="qwen"), "submit_plan", Plan,
                                  think=not a.no_think, max_calls=a.max_calls,
                                  check=check_plan(case, params, a.n, case.times[-1]), tag="counterfactual")
    if plan is None:
        raise SystemExit(f"no valid plan: {qwen.last_failure} (see {out}/transcript.jsonl)")
    params["_case"] = case.name
    written = []
    for k, x in enumerate(plan.experiments, 1):
        name = f"{case.name}_cf{k:02d}"
        text, js = build_input(template_text, params, name, x.intervention, consts, a.seed)
        js.pop("_case", None)
        js["counterfactual"].update(original=case.name, experiment=x.id)
        for d in [out] + ([a.moose_dir] if a.moose_dir else []):
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, f"{name}.i"), "w").write(text)
            json.dump(js, open(os.path.join(d, f"{name}.json"), "w"), indent=2)
        written.append(name)
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    rec = {"original": case.name, "created": stamp, "case_names": written, "plan": plan.model_dump(),
           "thinking": thoughts, "probes": lab.log, "tip_tol_um": a.tip_tol_um, "tip_prominence": a.tip_prominence}
    rec["sha256"] = hashlib.sha256(json.dumps(rec["plan"], sort_keys=True).encode()).hexdigest()
    json.dump(rec, open(os.path.join(out, "plan.json"), "w"), indent=2, ensure_ascii=False)
    L = [f"# Counterfactual plan for {case.name}", "", f"Created {stamp}; predictions fixed before any run "
         f"(sha256 {rec['sha256'][:12]}).", "", plan.rationale, ""]
    for name, x in zip(written, plan.experiments):
        L += [f"## {x.id} -> `{name}.i`", "", f"Question: {x.question}", "", f"- hypothesis: {x.hypothesis}",
              f"- rival: {x.rival}", f"- intervention: `{json.dumps(x.intervention.model_dump(exclude_defaults=True))}`",
              f"- compared at t = {x.t_eval_ms:g} ms", "", "| quantity | hypothesis | rival |", "|---|---|---|"]
        keys = {(p.quantity, p.y_um) for p in x.predictions + x.rival_predictions}
        fmt = lambda ps, k: next((f"{p.relation} {p.value or ''}" for p in ps if (p.quantity, p.y_um) == k), "-")
        L += [f"| {q}{'' if y is None else f' (y={y:g})'} | {fmt(x.predictions, (q, y))} | {fmt(x.rival_predictions, (q, y))} |"
              for q, y in sorted(keys, key=str)]
        L.append("")
    L += ["Next: run the inputs with MOOSE (e.g. batch.sh), convert the results with step0, then", "",
          f"    python counterfactual.py evaluate --plan {os.path.join(out, 'plan.json')} --data <data folder>"]
    open(os.path.join(out, "plan.md"), "w").write("\n".join(L) + "\n")
    print(f"[OK] {out}/plan.md; inputs: {', '.join(n + '.i' for n in written)}"
          + (f" (also in {a.moose_dir})" if a.moose_dir else ""))


# ---------------------------------------------------------------- evaluation

def nearest(case, t):
    i = int(min(range(len(case)), key=lambda j: abs(case.times[j] - t)))
    return i


def onset(case, prominence):
    for i in range(len(case)):
        if case.morphology(i).get("class") in ("transitional", "dendritic"):
            return float(case.times[i])
    return math.inf


def judge_prediction(p, orig, cf, Ly, tol_um, ons):
    """True / False / None (not measurable) for one prediction."""
    if p.quantity == "class":
        return cf["class"] == p.value, cf["class"], orig["class"]
    if p.quantity == "tip_near_y":
        hit = any(abs(y - p.y_um) <= tol_um for y in cf["tip_ys_um"])
        return hit == (p.relation == "is_true"), hit, any(abs(y - p.y_um) <= tol_um for y in orig["tip_ys_um"])
    if p.quantity == "onset_time":
        o, c = ons
    else:
        o, c = orig.get(p.quantity), cf.get(p.quantity)
    if o is None or c is None:
        return None, c, o
    if math.isinf(o) and math.isinf(c):
        return p.relation == "same", c, o
    scale = Ly if p.quantity.endswith("y_um") else max(abs(o), 1e-9) if not math.isinf(o) else 1.0
    tol = p.tolerance * scale
    res = {"greater": c > o + tol, "less": c < o - tol, "same": abs(c - o) <= tol}[p.relation] \
        if not (math.isinf(o) or math.isinf(c)) else {"greater": c > o, "less": c < o, "same": False}[p.relation]
    return bool(res), c, o


def evaluate(a):
    plan = json.load(open(a.plan))
    out = os.path.dirname(os.path.abspath(a.plan))
    tol_um = plan.get("tip_tol_um", a.tip_tol_um)
    prom = plan.get("tip_prominence", a.tip_prominence)
    if hashlib.sha256(json.dumps(plan["plan"], sort_keys=True).encode()).hexdigest() != plan["sha256"]:
        print("[WARN] plan.json predictions changed after they were written")
    orig = Case(os.path.join(a.data, plan["original"]), a.template, a.domain_um, source="jpg", jpg_size=a.jpg_size)
    results = []
    for name, x in zip(plan["case_names"], plan["plan"]["experiments"]):
        d = os.path.join(a.data, name)
        if not os.path.isdir(d):
            results.append({"id": x["id"], "case": name, "status": "not run / not converted"})
            continue
        cf = Case(d, a.template, a.domain_um, source="jpg", jpg_size=a.jpg_size)
        t = x["t_eval_ms"]
        if cf.times[-1] < t * 0.98:
            results.append({"id": x["id"], "case": name, "status": f"run ended at t = {cf.times[-1]:g} < {t:g} ms"})
            continue
        io_, ic = nearest(orig, t), nearest(cf, t)
        mo, mc = measure(orig, io_, prom), measure(cf, ic, prom)
        ons = (onset(orig, prom), onset(cf, prom))
        rows = {}
        for side in ("predictions", "rival_predictions"):
            rows[side] = []
            for p in x[side]:
                pp = Prediction(**p)
                ok, c_val, o_val = judge_prediction(pp, mo, mc, orig.domain_um[1], tol_um, ons)
                rows[side].append({**p, "passed": ok, "counterfactual": c_val, "original": o_val})
        score = {s: [r["passed"] for r in rows[s] if r["passed"] is not None] for s in rows}
        h_ok = bool(score["predictions"]) and all(score["predictions"])
        r_ok = bool(score["rival_predictions"]) and all(score["rival_predictions"])
        outcome = ("hypothesis supported" if h_ok and not r_ok else "rival supported" if r_ok and not h_ok
                   else "both fit (not separated)" if h_ok and r_ok else "neither fits")
        results.append({"id": x["id"], "case": name, "status": "evaluated", "outcome": outcome,
                        "t_original": float(orig.times[io_]), "t_counterfactual": float(cf.times[ic]),
                        "original": mo, "counterfactual": mc, **rows})
        side_by_side(orig, cf, io_, ic, x, os.path.join(out, f"{x['id']}_{name}.png"))
    reading = None
    done = [r for r in results if r["status"] == "evaluated"]
    if done and not a.no_qwen:
        reading = qwen_reading(a, plan, done, out)
    json.dump({"results": results, "reading": reading}, open(os.path.join(out, "evaluation.json"), "w"), indent=2,
              ensure_ascii=False, default=float)
    L = [f"# Counterfactual evaluation for {plan['original']}", "",
         "Verdicts come from code: each prediction stated in plan.json before the runs is checked on the "
         "counterfactual run against the original at the same time.", ""]
    for r, x in zip(results, plan["plan"]["experiments"]):
        L += [f"## {r['id']} ({r['case']}): {r.get('outcome', r['status'])}", "", f"Hypothesis: {x['hypothesis']}",
              f"Rival: {x['rival']}", ""]
        if r["status"] != "evaluated":
            continue
        L += [f"![{r['id']}]({r['id']}_{r['case']}.png)", "",
              "| side | quantity | relation | original | counterfactual | passed |", "|---|---|---|---|---|---|"]
        for side in ("predictions", "rival_predictions"):
            for p in r[side]:
                q = p["quantity"] + (f" (y={p['y_um']:g})" if p.get("y_um") is not None else "")
                L.append(f"| {'hyp.' if side == 'predictions' else 'rival'} | {q} | {p['relation']} {p.get('value') or ''} "
                         f"| {fmtv(p['original'])} | {fmtv(p['counterfactual'])} | {p['passed']} |")
        L.append("")
    if reading:
        L += ["## Qwen reading (draft)", "", reading["learned"], "", "Surprises:", ""]
        L += [f"- {s}" for s in reading["surprises"]]
        L += ["", f"Next question: {reading['next_question']}"]
    open(os.path.join(out, "evaluation.md"), "w").write("\n".join(L) + "\n")
    print(f"[OK] {out}/evaluation.md")


def fmtv(v):
    return f"{v:.4g}" if isinstance(v, float) and math.isfinite(v) else str(v)


def side_by_side(orig, cf, io_, ic, x, path):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
    for ax, case, i, lab in ((axes[0], orig, io_, "original"), (axes[1], cf, ic, "counterfactual")):
        ax.imshow(Image.open(io.BytesIO(case.render(i, "eta", size=384))))
        ax.set_title(f"{lab} {case.name}\nt = {case.times[i]:.4g} ms", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"{x['id']}: {json.dumps({k: v for k, v in x['intervention'].items() if v not in (None, [])})}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def qwen_reading(a, plan, done, out):
    imgs = [open(os.path.join(out, f"{r['id']}_{r['case']}.png"), "rb").read() for r in done]
    summary = [{"id": r["id"], "outcome": r["outcome"],
                "experiment": next(x for x in plan["plan"]["experiments"] if x["id"] == r["id"]),
                "checks": {s: [{k: p[k] for k in ("quantity", "relation", "original", "counterfactual", "passed")}
                               for p in r[s]] for s in ("predictions", "rival_predictions")}} for r in done]
    prompt = ("Counterfactual phase-field experiments on lithium deposition were run. For each, the image shows the "
              "original (left) and the counterfactual (right) eta field at the comparison time, and code checked the "
              "predictions made before the runs:\n" + json.dumps(summary, default=str) +
              f"\nWhat did these experiments teach about how this deposit formed? Base every statement on the code "
              f"checks; the images are for context. Write in {a.lang}.")
    try:
        qwen = from_args(a, os.path.join(out, "transcript.jsonl"))
        try:
            qwen.check_models([a.vision_model])
        except SystemExit as e:  # the code verdicts are still written
            print(f"[WARN] {e}")
            return None
        ans, _ = qwen.ask(
            a.vision_model, prompt, imgs, Reading, think=False, tag="cf_reading")
    except (urllib.error.URLError, TimeoutError, OllamaError) as e:
        print(f"[WARN] Ollama request failed: {e}")
        return None
    return ans.model_dump() if ans else None


def main(argv=None):
    a = parse_args(argv)
    propose(a) if a.cmd == "propose" else evaluate(a)


if __name__ == "__main__":
    main()
