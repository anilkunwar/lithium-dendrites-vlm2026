#!/usr/bin/env python3
"""Cross-case law distillation: a Qwen thinking model proposes physical laws over many cases; code fits them and
judges them on held-out cases.

Data: every data/<case>/ with params.json and eta JPGs (step0). Counterfactual runs that change the initial
surface or the noise field (counterfactual.py seed_bumps / quiet_noise_strip) are left out. For each case code measures, from the eta frames
decoded from the JPG colors (features.py):
  onset_time          first time the front is not uniform (step1 class); null = never (censored, left out of fits)
  front_speed         mean front speed (um/ms) up to the onset
  amp_growth_rate     slope of log(front amplitude) in time (1/ms) while 1 um <= amplitude <= 25 % of the width
  spacing             dominant wavelength of the front (um) at the first dendritic frame (else the last frame)
  n_tips_final, amplitude_final, length_ratio_final, front_final, duration
  nonuniform_final, dendritic_final   0/1, the targets of classification laws
Inputs a law may use: the sampled parameters, the template constants (Faraday, RT, alpha, Dl, c_0, c_s, molar_vol,
L2o, S2o, ...) and other observables (e.g. spacing as a function of front_speed); free coefficients are k1..k4.

The cases are split once into fit and held-out cases (--holdout-frac, --seed). Qwen sees the fit cases only: a
table summary, a scatter figure of every observable against the parameters, and montages of the last frames
ordered by a parameter. Its tools: correlations(target) and fit_law(target, expression, kind), which fits the
coefficients on the fit cases (several starts) and reports the fit and 5-fold cross-validated score. It then
submits laws. Code alone evaluates each submitted law on the held-out cases against the best one-parameter law that
code finds itself (linear or power law in each parameter):
  accepted   held-out score >= --min-r2 (regression, R^2 in the fitted space) or --min-auc (classification) and not
             worse than the baseline by more than 0.02
  weak       passes the threshold but the one-parameter baseline is as good
  rejected   otherwise
Accepted laws go to the law book (--lawbook), which is kept across sessions. Every session first refits each law
already in the book on the current data and records whether it still holds; laws are never deleted.

Output (--output, default <data>/summary/laws/<stamp>/): report.md, laws.json, features.json, fits.json,
scatter.png, montage_<param>.png, pred_vs_true.png, transcript.jsonl.

python laws.py --data ../data
python laws.py --data ../data --cases case_0* --holdout-frac 0.3 --lang Chinese
python laws.py --data ../data --no-qwen        # features, baselines and the law book check only
"""

from __future__ import annotations

import argparse
import ast
import datetime
import fnmatch
import io
import json
import math
import os
import urllib.error
from typing import List, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import least_squares, minimize
from scipy.stats import rankdata, spearmanr

from features import observables
from fields import DEFAULT_TEMPLATE, Case, read_template
from qwen_client import OllamaError, add_args, b64, from_args, submit_tool

REG_TARGETS = ("onset_time", "front_speed", "amp_growth_rate", "spacing", "n_tips_final", "amplitude_final",
               "length_ratio_final", "front_final")
CLS_TARGETS = ("nonuniform_final", "dendritic_final")
SKIP_PARAMS = {"seed", "SEED"}
COEFS = ("k1", "k2", "k3", "k4")
FUNCS = {"abs": np.abs, "log": np.log, "log10": np.log10, "exp": np.exp, "sqrt": np.sqrt, "tanh": np.tanh}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="../data")
    p.add_argument("--cases", nargs="+", help="case folder names or patterns (default: all with params.json)")
    p.add_argument("--output", help="default: <data>/summary/laws/<stamp>")
    p.add_argument("--lawbook", help="default: <data>/summary/laws/lawbook.json")
    p.add_argument("--holdout-frac", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-cases", type=int, default=8)
    p.add_argument("--min-r2", type=float, default=0.5)
    p.add_argument("--min-auc", type=float, default=0.8)
    p.add_argument("--source", choices=["jpg", "npy", "auto"], default="jpg")
    p.add_argument("--jpg-size", type=int, default=192)
    p.add_argument("--every", type=int, default=1, help="use every n-th frame (the last always)")
    p.add_argument("--tip-prominence", type=float, default=3.0)
    p.add_argument("--domain-um", type=float, nargs=2)
    p.add_argument("--template", default=DEFAULT_TEMPLATE)
    p.add_argument("--refresh", action="store_true", help="recompute cached features")
    p.add_argument("--no-qwen", action="store_true")
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--num-ctx", type=int, default=65536)
    p.add_argument("--reason-model", default="qwen3-vl:30b-a3b-thinking")
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--no-images", action="store_true", help="text-only reasoning model")
    p.add_argument("--max-calls", type=int, default=40)
    p.add_argument("--lang", default="English")
    add_args(p, instruct=False)
    a = p.parse_args(argv)
    root = os.path.join(a.data, "summary", "laws")
    a.output = a.output or os.path.join(root, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    a.lawbook = a.lawbook or os.path.join(root, "lawbook.json")
    return a


# ---------------------------------------------------------------- data

def case_dirs(a):
    names = sorted(d for d in os.listdir(a.data) if os.path.isfile(os.path.join(a.data, d, "params.json")))
    if a.cases:
        names = [n for n in names if any(fnmatch.fnmatch(n, pat) for pat in a.cases)]
    return [os.path.join(a.data, n) for n in names]


def build_table(a):
    """{case: {"params", "obs"}}, cached in <data>/summary/laws/features_cache.json by frame count."""
    cache_path = os.path.join(os.path.dirname(a.lawbook), "features_cache.json")
    cache = {} if a.refresh or not os.path.exists(cache_path) else json.load(open(cache_path))
    key = f"{a.source}:{a.jpg_size}:{a.every}:{a.tip_prominence}:{a.domain_um}"
    table = {}
    for d in case_dirs(a):
        name = os.path.basename(d)
        try:
            case = Case(d, a.template, a.domain_um, source=a.source, jpg_size=a.jpg_size)
        except (FileNotFoundError, ValueError) as e:
            print(f"[skip] {name}: {e}")
            continue
        cf = case.params.get("counterfactual") or {}
        if cf.get("kind") in ("seed_bumps", "quiet_noise_strip"):
            # changed initial surface or noise field: not a sample of the generator's parameter space
            print(f"[skip] {name}: counterfactual {cf['kind']}")
            continue
        c = cache.get(name)
        if c and c.get("key") == key and c.get("n_frames") == len(case):
            table[name] = c["row"]
            continue
        obs, _ = observables(case, a.every, a.tip_prominence)
        params = {k: float(v) for k, v in case.params.items() if isinstance(v, (int, float)) and k not in SKIP_PARAMS}
        table[name] = {"params": params, "obs": obs}
        cache[name] = {"key": key, "n_frames": len(case), "row": table[name]}
        print(f"[features] {name}: {obs['class_final']}, onset {obs['onset_time']}")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f)
    return table


def split(names, frac, seed):
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(sorted(names)))
    n_hold = max(1, int(round(frac * len(order))))
    return sorted(order[n_hold:]), sorted(order[:n_hold])


def columns(table, consts):
    """name -> array over the sorted cases: parameters, observables and template constants (constant columns)."""
    names = sorted(table)
    keys = sorted({k for r in table.values() for k in r["params"]})
    cols = {k: np.array([table[n]["params"].get(k, np.nan) for n in names], float) for k in keys}
    for k in (*REG_TARGETS, *CLS_TARGETS, "duration"):
        cols[k] = np.array([np.nan if table[n]["obs"].get(k) is None else table[n]["obs"][k] for n in names], float)
    for k, v in consts.items():
        if k not in cols:
            cols[k] = np.full(len(names), float(v))
    return names, cols


# ---------------------------------------------------------------- expressions

class Expr:
    """Safe numeric expression of column names and coefficients k1..k4."""
    OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}

    def __init__(self, text, allowed):
        self.text = text
        tree = ast.parse(text, mode="eval")
        self.names, self.coefs = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id in COEFS:
                    self.coefs.add(node.id)
                elif node.id in FUNCS:
                    continue
                elif node.id in allowed:
                    self.names.add(node.id)
                else:
                    raise ValueError(f"unknown name {node.id!r}")
            elif isinstance(node, ast.Call):
                if not (isinstance(node.func, ast.Name) and node.func.id in FUNCS) or node.keywords:
                    raise ValueError("only abs, log, log10, exp, sqrt, tanh calls are allowed")
            elif not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Load, ast.USub,
                                       ast.UAdd, *self.OPS)):
                raise ValueError(f"not allowed: {type(node).__name__}")
        self.tree = tree
        self.coefs = sorted(self.coefs)

    def __call__(self, env, k):
        env = {**env, **dict(zip(self.coefs, k))}

        def ev(n):
            if isinstance(n, ast.Expression):
                return ev(n.body)
            if isinstance(n, ast.Constant):
                return float(n.value)
            if isinstance(n, ast.Name):
                return env[n.id]
            if isinstance(n, ast.UnaryOp):
                return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
            if isinstance(n, ast.BinOp):
                return self.OPS[type(n.op)](ev(n.left), ev(n.right))
            return FUNCS[n.func.id](*[ev(x) for x in n.args])
        arrays = [v for v in env.values() if np.ndim(v)]
        with np.errstate(all="ignore"):
            out = np.asarray(ev(self.tree), float)
        return np.broadcast_to(out, arrays[0].shape).copy() if arrays else out


def r2(y, p):
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else None


def auc(y, s):
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return None
    r = rankdata(s)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


class Fitter:
    def __init__(self, cols, idx_fit, idx_hold):
        self.cols, self.fit_idx, self.hold_idx = cols, np.array(idx_fit), np.array(idx_hold)

    def rows(self, expr, target, idx):
        env = {k: self.cols[k][idx] for k in expr.names}
        y = self.cols[target][idx]
        ok = np.isfinite(y)
        for v in env.values():
            ok &= np.isfinite(v)
        return {k: v[ok] for k, v in env.items()}, y[ok], idx[ok]

    def fit(self, expr, target, idx, kind, loss, starts=8, seed=0):
        env, y, _ = self.rows(expr, target, idx)
        if len(y) < max(3, len(expr.coefs) + 2):
            raise ValueError(f"only {len(y)} usable cases for {target}")
        n = len(y)
        env = {k: v for k, v in env.items()} or {"_n": np.zeros(n)}
        rng = np.random.default_rng(seed)
        best = None
        for s in range(starts):
            k0 = np.ones(len(expr.coefs)) if s == 0 else rng.lognormal(0, 1.5, len(expr.coefs)) * rng.choice([-1, 1], len(expr.coefs))
            try:
                if kind == "classification":
                    def nll(k):
                        z = np.clip(expr(env, k), -50, 50)
                        if not np.all(np.isfinite(z)):
                            return 1e9
                        return float(np.mean(np.logaddexp(0, z) - y * z) + 1e-4 * np.sum(np.square(k)))
                    res = minimize(nll, k0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-10})
                    cost, k = res.fun, res.x
                else:
                    def resid(k):
                        p = expr(env, k)
                        if loss == "log":
                            p = np.log(np.maximum(p, 1e-300)) - np.log(y)
                        else:
                            p = p - y
                        return np.where(np.isfinite(p), p, 1e6)
                    if not expr.coefs:
                        k = np.array([])
                        cost = float(np.sum(resid(k) ** 2))
                    else:
                        res = least_squares(resid, k0, max_nfev=4000)
                        cost, k = float(np.sum(res.fun ** 2)), res.x
            except (ValueError, FloatingPointError, OverflowError):
                continue
            if best is None or cost < best[0]:
                best = (cost, k)
            if not expr.coefs:
                break
        if best is None:
            raise ValueError("no start converged")
        return best[1]

    def score(self, expr, target, idx, kind, loss, k):
        env, y, used = self.rows(expr, target, idx)
        if len(y) < 2:
            return None, used, y, None
        p = expr(env or {"_n": np.zeros(len(y))}, k)
        if kind == "classification":
            return auc(y, p), used, y, p
        if loss == "log":
            if np.any(y <= 0):
                return None, used, y, p
            return r2(np.log(y), np.log(np.maximum(p, 1e-300))), used, y, p
        return r2(y, p), used, y, p

    def cv(self, expr, target, kind, loss, folds=5):
        _, y, used = self.rows(expr, target, self.fit_idx)
        if len(used) < 6:
            return None
        parts = np.array_split(np.random.default_rng(1).permutation(used), min(folds, len(used) // 2))
        ys, ps = [], []
        for part in parts:
            train = np.setdiff1d(used, part)
            try:
                k = self.fit(expr, target, train, kind, loss, starts=4)
            except ValueError:
                return None
            env, yp, _ = self.rows(expr, target, part)
            ys.append(yp)
            ps.append(expr(env or {"_n": np.zeros(len(yp))}, k))
        y, p = np.concatenate(ys), np.concatenate(ps)
        if kind == "classification":
            return auc(y, p)
        if loss == "log":
            return r2(np.log(y), np.log(np.maximum(p, 1e-300))) if np.all(y > 0) else None
        return r2(y, p)


# ---------------------------------------------------------------- Qwen schema

class Law(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fit_id: str = Field(description="id (F..) returned by fit_law for this law")
    statement: str = Field(max_length=400, description="the law in words, with its physical meaning")
    physics: str = Field(max_length=800, description="derivation or mechanism behind the functional form")
    mechanism: Literal["ion_depletion", "field_focusing", "reaction_noise", "capillary_smoothing", "tip_competition",
                       "kinetic_limitation", "numerical_artifact", "empirical", "other"]
    cites: List[str] = Field(description="other fit ids compared with it")


class Distillation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    laws: List[Law] = Field(max_length=6)
    rejected_ideas: List[str] = Field(max_length=10, description="forms that were tried and failed, with fit ids")
    summary: str = Field(max_length=1500)


PROMPT = """You look for physical laws in a set of phase-field simulations of lithium electrodeposition (electrode at
the left, growth to the right, domain {Lx:g} x {Ly:g} um, time in ms). Every case differs in its sampled parameters.
From the eta images code measured observables per case.

Fit cases ({n_fit}); held-out cases exist but you cannot see them.
Columns (fit cases: n non-missing, min, median, max):
{summary}

Observables: onset_time (first non-uniform time; missing = never became non-uniform, those cases are left out),
front_speed (um/ms before onset), amp_growth_rate (1/ms, exponential growth of the front amplitude), spacing (um,
finger spacing), n_tips_final, amplitude_final (um), length_ratio_final (interface length / height),
front_final (um), nonuniform_final and dendritic_final (0/1).
Template constants available as names: {consts}.
{laws_note}{images_note}
Useful physics: Sand's time tau ~ pi*Dl*(c_0*Faraday)^2/(4*i^2) with i ~ Faraday*c_s*front_speed; Mullins-Sekerka
lambda ~ 2*pi*sqrt(3*d0*Dl/v) with d0 = sigma*molar_vol/RT; Butler-Volmer rate ~ L2o*exp(alpha*Faraday*|POT_LEFT|/RT);
the noise amplitude Noise seeds perturbations. Units: Dl m^2/s, lengths here um, times ms; convert or absorb the
factors into coefficients.

Tools: correlations(target); fit_law(target, expression, kind, loss) with free coefficients k1..k4, e.g.
"k1*exp(k2*abs(POT_LEFT))", "k1*front_speed**k2", classification "k1*(abs(POT_LEFT) - k2) + k3*Noise"
(probability = logistic of the expression). Prefer forms derived from physics with few coefficients; compare them
with simpler rivals. Submit at most 6 laws with submit_laws, citing fit ids. Write text in {lang}."""


class Session:
    def __init__(self, a, table, consts):
        self.a = a
        self.names, self.cols = columns(table, consts)
        self.consts = consts
        fit, hold = split(self.names, a.holdout_frac, a.seed)
        self.fit_names, self.hold_names = fit, hold
        pos = {n: i for i, n in enumerate(self.names)}
        self.fitter = Fitter(self.cols, [pos[n] for n in fit], [pos[n] for n in hold])
        self.params = sorted(k for k in self.cols if k not in consts and k not in (*REG_TARGETS, *CLS_TARGETS, "duration"))
        self.fits = {}

    def allowed(self, target):
        return set(self.cols) - {target}

    def correlations(self, target):
        if target not in (*REG_TARGETS, *CLS_TARGETS):
            return {"error": f"target must be one of {REG_TARGETS + CLS_TARGETS}"}
        idx = self.fitter.fit_idx
        y = self.cols[target][idx]
        out = {}
        for k in self.params + [t for t in REG_TARGETS if t != target]:
            x = self.cols[k][idx]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 4 and np.ptp(x[ok]) > 0 and np.ptp(y[ok]) > 0:
                out[k] = round(float(spearmanr(x[ok], y[ok]).correlation), 3)
        return {"target": target, "spearman": dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))}

    def fit_law(self, target, expression, kind="regression", loss="linear"):
        if target not in (*REG_TARGETS, *CLS_TARGETS):
            return {"error": f"target must be one of {REG_TARGETS + CLS_TARGETS}"}
        kind = "classification" if target in CLS_TARGETS else "regression"
        if loss not in ("linear", "log"):
            loss = "linear"
        try:
            e = Expr(expression, self.allowed(target))
            k = self.fitter.fit(e, target, self.fitter.fit_idx, kind, loss)
        except (ValueError, SyntaxError, KeyError) as err:
            return {"error": str(err)}
        sc, used, y, p = self.fitter.score(e, target, self.fitter.fit_idx, kind, loss, k)
        fid = f"F{len(self.fits) + 1}"
        rec = {"id": fid, "target": target, "expression": expression, "kind": kind, "loss": loss,
               "coefficients": dict(zip(e.coefs, map(float, k))), "n": int(len(used)),
               ("auc_fit" if kind == "classification" else "r2_fit"): sc,
               ("auc_cv" if kind == "classification" else "r2_cv"): self.fitter.cv(e, target, kind, loss)}
        if kind == "regression" and p is not None and len(y):
            worst = np.argsort(-np.abs(p - y))[:3]
            rec["largest_residuals"] = [{"case": self.names[used[j]], "true": float(y[j]), "pred": float(p[j])} for j in worst]
        self.fits[fid] = rec
        return {k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in rec.items()}

    def dispatch(self, name, args):
        if name == "correlations":
            return self.correlations(**args)
        if name == "fit_law":
            return self.fit_law(**args)
        return {"error": f"unknown tool {name}"}

    def tools(self):
        t = lambda n, d, props, req: {"type": "function", "function": {"name": n, "description": d, "parameters": {
            "type": "object", "properties": props, "required": req}}}
        targets = {"type": "string", "enum": list(REG_TARGETS + CLS_TARGETS)}
        return [t("correlations", "Spearman correlation of a target with every parameter and observable (fit cases).",
                  {"target": targets}, ["target"]),
                t("fit_law", "Fit the coefficients k1..k4 of an expression to a target on the fit cases; returns the "
                  "fit score, 5-fold cross-validated score and the largest residuals. loss 'log' fits log(target).",
                  {"target": targets, "expression": {"type": "string"},
                   "kind": {"type": "string", "enum": ["regression", "classification"]},
                   "loss": {"type": "string", "enum": ["linear", "log"]}}, ["target", "expression"])]

    # ------------------------------------------------------------ code judgment
    def baseline(self, target, kind, loss):
        """Best one-parameter law found by code (cross-validated on the fit cases): linear or power law."""
        best = None
        for p in self.params:
            if np.nanstd(self.cols[p]) == 0:
                continue
            forms = [f"k1*{p} + k2"] if kind == "classification" else [f"k1*{p} + k2", f"k1*abs({p})**k2"]
            for form in forms:
                try:
                    e = Expr(form, self.allowed(target))
                    cv = self.fitter.cv(e, target, kind, loss)
                except (ValueError, KeyError):
                    continue
                if cv is not None and (best is None or cv > best[0]):
                    best = (cv, form)
        if best is None:
            return None
        e = Expr(best[1], self.allowed(target))
        k = self.fitter.fit(e, target, self.fitter.fit_idx, kind, loss)
        hold, *_ = self.fitter.score(e, target, self.fitter.hold_idx, kind, loss, k)
        return {"expression": best[1], "cv": best[0], "holdout": hold}

    def judge(self, rec):
        a = self.a
        e = Expr(rec["expression"], self.allowed(rec["target"]))
        k = np.array([rec["coefficients"][c] for c in e.coefs])
        hold, used, y, p = self.fitter.score(e, rec["target"], self.fitter.hold_idx, rec["kind"], rec["loss"], k)
        base = self.baseline(rec["target"], rec["kind"], rec["loss"])
        thr = a.min_auc if rec["kind"] == "classification" else a.min_r2
        bh = base["holdout"] if base and base["holdout"] is not None else None
        if hold is None:
            verdict = "untestable"
        elif hold < thr:
            verdict = "rejected"
        elif bh is not None and hold < bh - 0.02:
            verdict = "weak"
        else:
            verdict = "accepted"
        return {"holdout": hold, "n_holdout": int(len(used)), "baseline": base, "threshold": thr, "verdict": verdict,
                "holdout_points": {"true": y.tolist(), "pred": None if p is None else np.asarray(p).tolist(),
                                   "cases": [self.names[i] for i in used]}}

    def validity(self, rec):
        e = Expr(rec["expression"], self.allowed(rec["target"]))
        idx = self.fitter.fit_idx
        return {n: [float(np.nanmin(self.cols[n][idx])), float(np.nanmax(self.cols[n][idx]))]
                for n in e.names if n not in self.consts}


# ---------------------------------------------------------------- figures

def scatter(s, path):
    xs = [p for p in s.params if np.nanstd(s.cols[p]) > 0][:6]
    ys = [t for t in REG_TARGETS if np.isfinite(s.cols[t]).sum() >= 3] + [t for t in CLS_TARGETS]
    if not xs or not ys:
        return None
    idx = s.fitter.fit_idx
    cls = s.cols["dendritic_final"][idx] + s.cols["nonuniform_final"][idx]
    fig, axes = plt.subplots(len(ys), len(xs), figsize=(2.3 * len(xs), 1.9 * len(ys)), squeeze=False)
    for r, t in enumerate(ys):
        for c, p in enumerate(xs):
            ax = axes[r, c]
            ax.scatter(s.cols[p][idx], s.cols[t][idx], c=cls, cmap="coolwarm", vmin=0, vmax=2, s=10)
            if r == len(ys) - 1:
                ax.set_xlabel(p, fontsize=8)
            if c == 0:
                ax.set_ylabel(t, fontsize=7)
            ax.tick_params(labelsize=6)
    fig.suptitle("fit cases; color: blue uniform, grey transitional, red dendritic (final)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def montage(s, a, param, path, n=12):
    idx = [i for i in s.fitter.fit_idx if np.isfinite(s.cols[param][i])]
    if len(idx) < 2:
        return None
    idx = sorted(idx, key=lambda i: s.cols[param][i])
    pick = [idx[j] for j in np.linspace(0, len(idx) - 1, min(n, len(idx))).round().astype(int)]
    cols = min(6, len(pick))
    rows = -(-len(pick) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, pick):
        case = Case(os.path.join(a.data, s.names[i]), a.template, a.domain_um, source=a.source, jpg_size=a.jpg_size)
        ax.imshow(Image.open(io.BytesIO(case.render(len(case) - 1, "eta", size=192))))
        ax.set_title(f"{param}={s.cols[param][i]:.3g}\nt={case.times[-1]:.3g}", fontsize=7)
    fig.suptitle(f"last frame of fit cases ordered by {param}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def pred_plot(rows, path):
    rows = [r for r in rows if r["judge"]["holdout_points"]["pred"] is not None and r["kind"] == "regression"]
    if not rows:
        return
    fig, axes = plt.subplots(1, len(rows), figsize=(3.4 * len(rows), 3.3), squeeze=False)
    for ax, r in zip(axes[0], rows):
        hp = r["judge"]["holdout_points"]
        ax.scatter(hp["true"], hp["pred"], s=14, c="C3")
        lo, hi = min(hp["true"] + hp["pred"]), max(hp["true"] + hp["pred"])
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_title(f"{r['fit_id']} {r['target']}\nheld-out score {r['judge']['holdout']}", fontsize=8)
        ax.set_xlabel("measured"), ax.set_ylabel("law")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- main

def recheck_book(s, book):
    """Refit every law of the book on the current fit cases and judge it on the current held-out cases."""
    out = []
    for law in book:
        try:
            rec = s.fit_law(law["target"], law["expression"], law["kind"], law["loss"])
            if "error" in rec:
                raise ValueError(rec["error"])
            j = s.judge(s.fits[rec["id"]])
            status = {"date": datetime.date.today().isoformat(), "n_cases": len(s.names), "verdict": j["verdict"],
                      "holdout": j["holdout"], "coefficients": s.fits[rec["id"]]["coefficients"]}
        except (ValueError, KeyError) as e:
            status = {"date": datetime.date.today().isoformat(), "verdict": "untestable", "error": str(e)}
        law.setdefault("history", []).append(status)
        out.append({"law": law["id"], "statement": law["statement"], **status})
    return out


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(a.output, exist_ok=True)
    consts, _ = read_template(a.template)
    table = build_table(a)
    if len(table) < a.min_cases:
        raise SystemExit(f"{len(table)} usable cases; need at least --min-cases {a.min_cases}")
    with open(os.path.join(a.output, "features.json"), "w") as f:
        json.dump(table, f, indent=1)
    s = Session(a, table, consts)
    book = json.load(open(a.lawbook)) if os.path.exists(a.lawbook) else []
    rechecked = recheck_book(s, book)
    answer, thoughts, rows = None, [], []
    if not a.no_qwen:
        summary = "\n".join(f"  {k}: n={np.isfinite(s.cols[k][s.fitter.fit_idx]).sum()}, "
                            + ", ".join(f"{np.nanpercentile(s.cols[k][s.fitter.fit_idx], q):.4g}" for q in (0, 50, 100))
                            for k in s.params + list(REG_TARGETS + CLS_TARGETS)
                            if np.isfinite(s.cols[k][s.fitter.fit_idx]).any())
        images, note = [], ""
        if not a.no_images:
            paths = [scatter(s, os.path.join(a.output, "scatter.png"))]
            for p in ("POT_LEFT", "Noise"):
                if p in s.params:
                    paths.append(montage(s, a, p, os.path.join(a.output, f"montage_{p}.png")))
            paths = [p for p in paths if p]
            images = [open(p, "rb").read() for p in paths]
            note = "Images, in order: " + ", ".join(os.path.basename(p) for p in paths) + \
                   " (scatter of observables vs. parameters; last eta frames ordered by a parameter, yellow = metal).\n"
        laws_note = ""
        if book:
            laws_note = "Laws already in the law book (refit on these data):\n" + "\n".join(
                f"  {r['law']}: {r['statement']} -> {r['verdict']} (held-out {r.get('holdout')})" for r in rechecked) + \
                "\nLook for new laws or better forms; you may refit these.\n"
        dom = Case(os.path.join(a.data, s.names[0]), a.template, a.domain_um, source=a.source,
                   jpg_size=a.jpg_size).domain_um
        prompt = PROMPT.format(Lx=dom[0], Ly=dom[1], n_fit=len(s.fit_names), summary=summary,
                               consts=", ".join(sorted(consts)), laws_note=laws_note, images_note=note, lang=a.lang)
        qwen = from_args(a, os.path.join(a.output, "transcript.jsonl"))
        qwen.check_models([a.reason_model])
        msgs = [{"role": "user", "content": prompt, **({"images": b64(images)} if images else {})}]

        def check(d):
            bad = [l.fit_id for l in d.laws if l.fit_id not in s.fits]
            bad += [c for l in d.laws for c in l.cites if c not in s.fits]
            return [f"unknown fit ids {bad}"] if bad else []
        try:
            answer, thoughts = qwen.session(a.reason_model, msgs, s.tools() + [submit_tool(
                "submit_laws", Distillation, "Submit the laws (fit ids from fit_law).")], s.dispatch, "submit_laws",
                Distillation, think=not a.no_think, max_calls=a.max_calls, check=check, tag="laws")
        except (urllib.error.URLError, TimeoutError, OllamaError) as e:
            print(f"[WARN] Ollama request failed: {e}")
        if answer is None and qwen.last_failure:
            print(f"[WARN] {qwen.last_failure}")
        if answer:
            for law in answer.laws:
                rec = s.fits[law.fit_id]
                rows.append({**law.model_dump(), **rec, "judge": s.judge(rec), "validity": s.validity(rec)})
            today = datetime.date.today().isoformat()
            for r in rows:
                if r["judge"]["verdict"] == "accepted":
                    book.append({"id": f"LAW{len(book) + 1}", "date": today, "target": r["target"],
                                 "expression": r["expression"], "kind": r["kind"], "loss": r["loss"],
                                 "coefficients": r["coefficients"], "statement": r["statement"],
                                 "physics": r["physics"], "mechanism": r["mechanism"], "validity": r["validity"],
                                 "holdout": r["judge"]["holdout"], "n_cases": len(s.names),
                                 "fit_cases": s.fit_names, "holdout_cases": s.hold_names, "history": []})
    with open(a.lawbook, "w") as f:
        json.dump(book, f, indent=2, ensure_ascii=False)
    with open(os.path.join(a.output, "fits.json"), "w") as f:
        json.dump(s.fits, f, indent=2)
    with open(os.path.join(a.output, "laws.json"), "w") as f:
        json.dump({"laws": rows, "answer": answer.model_dump() if answer else None, "rechecked": rechecked,
                   "thinking": thoughts, "fit_cases": s.fit_names, "holdout_cases": s.hold_names}, f, indent=2,
                  ensure_ascii=False)
    pred_plot(rows, os.path.join(a.output, "pred_vs_true.png"))
    report(a, s, rows, answer, rechecked)
    print(f"[OK] {os.path.join(a.output, 'report.md')}; law book: {a.lawbook} ({len(book)} laws)")


def report(a, s, rows, answer, rechecked):
    L = [f"# Law distillation over {len(s.names)} cases", "",
         f"Data: {a.data} ({a.source}); fit cases {len(s.fit_names)}, held-out {len(s.hold_names)} (seed {a.seed}). "
         f"Model: `{a.reason_model}`. Fits tried: {len(s.fits)}. Verdicts on held-out cases come from code.", ""]
    if rechecked:
        L += ["## Law book recheck", "", "| law | statement | verdict | held-out |", "|---|---|---|---|"]
        L += [f"| {r['law']} | {r['statement']} | {r['verdict']} | {r.get('holdout')} |" for r in rechecked]
        L.append("")
    if rows:
        L += ["## Proposed laws", "", "![held-out](pred_vs_true.png)", "",
              "| fit | target | expression | coefficients | CV (fit cases) | held-out | baseline (held-out) | verdict |",
              "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            j = r["judge"]
            cv = r.get("r2_cv", r.get("auc_cv"))
            b = j["baseline"]
            L.append(f"| {r['fit_id']} | {r['target']} | `{r['expression']}` ({r['loss']}) | "
                     f"{', '.join(f'{k}={v:.4g}' for k, v in r['coefficients'].items())} | {cv} | {j['holdout']} "
                     f"(n={j['n_holdout']}) | {('`' + b['expression'] + '` ' + str(b['holdout'])) if b else '-'} | "
                     f"**{j['verdict']}** |")
        L += [""]
        for r in rows:
            L += [f"- **{r['fit_id']}** ({r['mechanism']}): {r['statement']} Physics: {r['physics']} "
                  f"Valid for {r['validity']}."]
        L += ["", "## Qwen summary (draft)", "", answer.summary, "", "Rejected ideas:", ""]
        L += [f"- {x}" for x in answer.rejected_ideas]
    L += ["", "## Caveats", "",
          "- Observables come from eta decoded from JPG colors; onset and classes use step1's thresholds.",
          "- Censored onsets (never non-uniform) are left out of onset_time fits.",
          "- A law is valid only inside the parameter ranges of its fit cases (column `validity`).",
          "- R^2 of log-loss laws is computed on log(target)."]
    with open(os.path.join(a.output, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
