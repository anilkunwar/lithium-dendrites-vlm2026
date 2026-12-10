#!/usr/bin/env python3
"""How do the simulation parameters, alone and together, change the morphology? A study on the surrogate.

All independent parameters of the case generator (default: every model input that is not derived or a
seed, e.g. POT_LEFT, Noise, sigma, width_elements) are varied over their training ranges; the derived
parameters (kappa, W, interface width, L1o) are recomputed for every point, as in explore_agent.py.
Every point gets --samples images per time from the same starting noise (common random numbers), and
the eta of each image is measured with step1's metrics. Per point and time the study keeps the sample
mean and spread of front_mean, front_max, amplitude, roughness, length_ratio, detached_area, and the
shares of non-uniform and dendritic samples (p_nonuniform, p_dendritic).

Parts (--parts, all by default):
  oat     one-at-a-time response curves: each parameter over its range, the others at the base values;
          plus a montage of eta images along each sweep
  ice     the same sweeps from several base points (individual conditional expectation curves) and their
          mean (partial dependence): curves that are not parallel mean the parameter's effect depends on
          the others (coupling)
  pairs   for every pair, a grid with the others at the base values: maps of each metric and the
          interaction share H^2 = sum(f - f_i - f_j + f_mean)^2 / sum(f - f_mean)^2 on the grid
          (0 = the two effects add up, 1 = only the combination matters)
  sobol   global variance decomposition over the whole range (Saltelli/Jansen estimators on a scrambled
          Sobol sequence, bootstrap intervals): S1 = share of a parameter alone, ST = share including all
          its interactions; ST - S1 = how much of its influence is coupling
  time    the metrics against time for the low, middle and high value of each parameter
  data    the MOOSE cases themselves: each metric against each parameter at the frame closest to t_eval,
          next to the surrogate's one-at-a-time curve (a check on the surrogate, not a controlled study)

Outputs in --output (default <run>/effect_study/<stamp>): report.md with the figures and tables,
summary.json, results.json (raw numbers; --plot-only redraws from it), and the PNG figures.
With --qwen, Qwen drafts an interpretation whose cited evidence keys are checked against summary.json.

Run from param_diffusion/:
python effect_study.py --run runs/basev2 --t-eval 10000
python effect_study.py --run runs/basev2 --t-eval 10000 --params POT_LEFT Noise sigma --parts oat pairs sobol
python effect_study.py --run runs/basev2 --t-eval 10000 --sobol-n 256 --samples 4 --qwen
python effect_study.py --run runs/basev2 --plot-only --output runs/basev2/effect_study/<stamp>
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time as _time
import urllib.error
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import qmc, spearmanr

from data import decode, discover_cases, frame_times
from explore_agent import Space
from surrogate import DEFAULT_TEMPLATE, METRICS, Surrogate, morphology, save_json, tolist
from validate_surrogate import ask_qwen, flatten

ALL_PARTS = ("oat", "ice", "pairs", "sobol", "time", "data")
STAT_METRICS = (*METRICS, "p_nonuniform", "p_dendritic")
KEY_METRICS = ("front_mean", "amplitude", "length_ratio", "p_nonuniform")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="training output folder")
    p.add_argument("--model", default="best_model")
    p.add_argument("--data", help="data root (default: the one used in training)")
    p.add_argument("--template", default=DEFAULT_TEMPLATE)
    p.add_argument("--params", nargs="*", help="parameters to study (default: all independent ones)")
    p.add_argument("--parts", nargs="*", default=list(ALL_PARTS), choices=ALL_PARTS)
    p.add_argument("--data-roles", nargs="+", choices=["train", "val", "test", "unseen"], default=["train", "val"],
                   help="case roles included in the observed-data comparison (default: train val)")
    p.add_argument("--base-case", help="base values from this case (default: training medians)")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a base value")
    p.add_argument("--t-eval", type=float, help="time of the analysis (default: 25th percentile of the training "
                                                "cases' last times)")
    p.add_argument("--times", type=float, nargs="+", help="times for the 'time' part (default: 4 up to t-eval)")
    p.add_argument("--metrics", nargs="*", default=list(KEY_METRICS), choices=STAT_METRICS,
                   help="metrics shown in the figures (all are computed)")
    p.add_argument("--samples", type=int, default=4, help="images per (point, time)")
    p.add_argument("--steps", type=int, default=25, help="DDIM steps")
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--oat-points", type=int, default=9)
    p.add_argument("--ice-bases", type=int, default=6, help="base points for the ICE curves")
    p.add_argument("--grid", type=int, default=7, help="points per axis of the pair grids")
    p.add_argument("--sobol-n", type=int, default=128, help="Sobol base samples N (power of 2); cost N*(d+2) points")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--resolve-factor", type=float, default=2.0,
                   help="an effect is resolved only if its range is at least this many times the sample std")
    p.add_argument("--qwen", action="store_true", help="let Qwen draft an interpretation (checked against the numbers)")
    p.add_argument("--qwen-model", default="qwen3-vl:30b-a3b-instruct")
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--lang", default="English")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--plot-only", action="store_true", help="redraw figures and report from results.json")
    p.add_argument("--output", help="default: <run>/effect_study/<stamp>")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


# ---------------------------------------------------------------- evaluation engine

@torch.no_grad()
def sample_from(model, ddim, params, time, x, num_steps, guidance):
    """DDIM from given starting noise x (deterministic, eta = 0): the same x gives common random numbers."""
    ddim.set_timesteps(num_steps, device=x.device)
    B = x.shape[0]
    for t in ddim.timesteps:
        tt = t.expand(B)
        if guidance != 1.0:
            drop = torch.cat([torch.zeros(B, dtype=torch.bool, device=x.device),
                              torch.ones(B, dtype=torch.bool, device=x.device)])
            out = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([params, params]), torch.cat([time, time]), drop)
            cond, uncond = out.chunk(2)
            out = uncond + guidance * (cond - uncond)
        else:
            out = model(x, tt, params, time)
        x = ddim.step(out, t, x).prev_sample
    return x


class Engine:
    """Evaluates many parameter points at once; sample k of every point starts from the same noise."""

    def __init__(self, sur, a):
        self.sur, self.a = sur, a
        m = sur.model
        if a.guidance != 1.0 and m.null_cond is None:
            raise ValueError("--guidance needs a model trained with --cond-dropout > 0")
        self.dtype = next(m.parameters()).dtype
        g = torch.Generator(device=sur.device).manual_seed(a.seed)
        c, s = m.config.num_channels, m.config.sample_size
        self.noise = torch.randn((a.samples, c, s, s), generator=g, device=sur.device, dtype=self.dtype)
        self.calls = 0

    def run(self, points, times, keep_images=False):
        """points: list of full parameter dicts. Returns stats {metric: {"mean","std"}: (P, T)} and images."""
        P, T, S = len(points), len(times), self.a.samples
        pz = torch.stack([self.sur.cond.params(p) for p in points]).to(self.sur.device, self.dtype)
        tz = self.sur.cond.time(times).to(self.sur.device, self.dtype)
        conds = [(i, j, k) for i in range(P) for j in range(T) for k in range(S)]
        vals = {m: np.zeros((P, T, S)) for m in METRICS}
        cls = np.empty((P, T, S), dtype=object)
        images = np.zeros((P, T, 3, self.sur.size, self.sur.size), dtype=np.uint8) if keep_images else None
        for s in range(0, len(conds), self.a.batch_size):
            ch = conds[s:s + self.a.batch_size]
            ii, jj, kk = (torch.tensor([c[n] for c in ch], device=self.sur.device) for n in range(3))
            x = sample_from(self.sur.model, self.sur.ddim, pz[ii], tz[jj], self.noise[kk], self.a.steps, self.a.guidance)
            img = decode(x.float().cpu())
            etas = self.sur.eta(img)
            for (i, j, k), e, im in zip(ch, etas, img):
                m = morphology(e, self.a.threshold)
                for name in METRICS:
                    vals[name][i, j, k] = m[name]
                cls[i, j, k] = m["class"]
                if keep_images and k == 0:
                    images[i, j] = (self.sur.eta_rgb(im).numpy() * 255).round().astype(np.uint8)
        self.calls += len(conds)
        stats = {m: {"mean": vals[m].mean(-1), "std": vals[m].std(-1)} for m in METRICS}
        nonu = np.vectorize(lambda c: c in ("transitional", "dendritic"))(cls).astype(float)
        dend = np.vectorize(lambda c: c == "dendritic")(cls).astype(float)
        stats["p_nonuniform"] = {"mean": nonu.mean(-1), "std": nonu.std(-1)}
        stats["p_dendritic"] = {"mean": dend.mean(-1), "std": dend.std(-1)}
        return stats, images


# ---------------------------------------------------------------- study parts

class Study:
    def __init__(self, a):
        self.a = a
        self.sur = Surrogate(a.run, a.model, a.data, a.template)
        names = a.params or self.sur.independent
        bad = [n for n in names if n not in self.sur.independent]
        if bad:
            raise ValueError(f"{bad} cannot be varied; independent parameters: {self.sur.independent}")
        self.names = list(names)
        dirs = discover_cases(self.sur.data, variables=["eta"])
        self.dirs = dirs
        train = [n for n in self.sur.split.get("train", {}) if n in dirs]
        if not train:
            raise ValueError("no training cases under the data root; pass --data")
        train_params = [self.sur.case_params(dirs[n]) for n in train]
        mismatch = self.sur.check_derived(dict(zip(train, train_params)))
        if mismatch:
            raise ValueError(f"derived parameters of {len(mismatch)} training cases differ from surrogate.derive(), "
                             f"e.g. {next(iter(mismatch.items()))}")
        self.space = Space(self.names, train_params, self.sur.cond.log)
        self.base, self.base_label = self._base(train_params)
        ends = [self.sur.end_times()[n] for n in train if n in self.sur.end_times()]
        self.t_eval = a.t_eval if a.t_eval is not None else float(np.percentile(ends, 25))
        self.ended_before = float(np.mean([e < self.t_eval for e in ends]))
        self.times = sorted(a.times) if a.times else np.linspace(self.t_eval / 4, self.t_eval, 4).tolist()
        self.engine = Engine(self.sur, a)

    def _base(self, train_params):
        cn = self.sur.cond.names
        if self.a.base_case:
            base, label = self.sur.case_params(self.dirs[self.a.base_case]), f"case {self.a.base_case}"
        else:
            base, label = {k: float(np.median([p[k] for p in train_params])) for k in cn}, "training medians"
        base = {k: base[k] for k in cn}
        for item in self.a.set:
            k, _, v = item.partition("=")
            base[k] = float(v)
            label += f", {k}={v}"
        return self.sur.complete(base, {}), label

    def point(self, values):
        """values: {param: value} for some of the studied parameters -> full, consistent parameter set."""
        return self.sur.complete(self.base, values)

    def axis_values(self, i, n):
        return [self.space.from_u([u if j == i else 0.0 for j in range(len(self.names))])[self.names[i]]
                for u in np.linspace(0, 1, n)]

    def base_u(self):
        return [float(np.clip(self.space.to_u({n: self.base[n] for n in self.names})[i], 0, 1))
                for i in range(len(self.names))]

    # -------------------------------------------- parts

    def oat(self):
        out = {}
        for i, n in enumerate(self.names):
            xs = self.axis_values(i, self.a.oat_points)
            stats, imgs = self.engine.run([self.point({n: x}) for x in xs], [self.t_eval], keep_images=True)
            out[n] = {"x": xs, "stats": {m: {k: v[:, 0] for k, v in s.items()} for m, s in stats.items()},
                      "images": imgs[:, 0]}
            print(f"oat {n}: {len(xs)} points", flush=True)
        return out

    def ice(self):
        rng = np.random.default_rng(self.a.seed + 1)
        bases_u = qmc.Sobol(len(self.names), scramble=True, seed=rng).random(self.a.ice_bases)
        out = {}
        for i, n in enumerate(self.names):
            xs = self.axis_values(i, self.a.oat_points)
            pts, labels = [], []
            for b in bases_u:
                bvals = self.space.from_u(b)
                labels.append({k: v for k, v in bvals.items() if k != n})
                pts += [self.point({**bvals, n: x}) for x in xs]
            stats, _ = self.engine.run(pts, [self.t_eval])
            curves = {m: s["mean"][:, 0].reshape(len(bases_u), len(xs)) for m, s in stats.items()}
            out[n] = {"x": xs, "bases": labels, "curves": curves,
                      "spread": {m: float(np.mean(np.std(c - c.mean(1, keepdims=True), axis=0))) for m, c in curves.items()}}
            print(f"ice {n}: {len(bases_u)} bases x {len(xs)} points", flush=True)
        return out

    def pairs(self):
        out = {}
        g = self.a.grid
        for i in range(len(self.names)):
            for j in range(i + 1, len(self.names)):
                ni, nj = self.names[i], self.names[j]
                xi, xj = self.axis_values(i, g), self.axis_values(j, g)
                pts = [self.point({ni: a_, nj: b_}) for a_ in xi for b_ in xj]
                stats, _ = self.engine.run(pts, [self.t_eval])
                maps = {m: s["mean"][:, 0].reshape(g, g) for m, s in stats.items()}
                out[f"{ni}|{nj}"] = {"x": xi, "y": xj, "maps": maps,
                                     "maps_std": {m: s["std"][:, 0].reshape(g, g) for m, s in stats.items()},
                                     "H2": {m: interaction_share(f) for m, f in maps.items()}}
                print(f"pairs {ni} x {nj}: {g * g} points", flush=True)
        return out

    def sobol(self):
        d, N = len(self.names), self.a.sobol_n
        if N & (N - 1):
            raise ValueError("--sobol-n must be a power of 2")
        AB = qmc.Sobol(2 * d, scramble=True, seed=self.a.seed + 2).random(N)
        A, B = AB[:, :d], AB[:, d:]
        mats = [A, B] + [np.where(np.arange(d) == k, B, A) for k in range(d)]  # A_B^(k): column k from B
        pts = [self.point(self.space.from_u(u)) for M in mats for u in M]
        print(f"sobol: {len(pts)} points ({N} x {d + 2})", flush=True)
        stats, _ = self.engine.run(pts, [self.t_eval])
        rng = np.random.default_rng(self.a.seed + 3)
        out = {"N": N, "indices": {}}
        for m, s in stats.items():
            f = s["mean"][:, 0].reshape(d + 2, N)
            out["indices"][m] = sobol_indices(f[0], f[1], f[2:], self.names, self.a.bootstrap, rng)
        return out

    def time(self):
        out = {}
        for i, n in enumerate(self.names):
            xs = self.axis_values(i, 3)
            stats, _ = self.engine.run([self.point({n: x}) for x in xs], self.times)
            out[n] = {"x": xs, "stats": stats}
            print(f"time {n}: 3 values x {len(self.times)} times", flush=True)
        return out

    def data(self):
        rows = []
        for name, d in self.dirs.items():
            role = next((role for role in ("train", "val", "test") if name in self.sur.split.get(role, {})), "unseen")
            if role not in self.a.data_roles:
                continue
            _, times = frame_times(d, ["eta"])
            if not len(times) or times.max() < self.t_eval:
                continue
            t = float(times[np.argmin(np.abs(times - self.t_eval))])
            eta = self.sur.reference_eta(d, t)
            m = morphology(eta, self.a.threshold)
            p = self.sur.case_params(d)
            rows.append({"case": name, "time": t, **{n: p[n] for n in self.names}, **{k: m[k] for k in METRICS},
                         "p_nonuniform": float(m["class"] in ("transitional", "dendritic")),
                         "p_dendritic": float(m["class"] == "dendritic"),
                         "role": role})
        print(f"data: {len(rows)} MOOSE cases reach t = {self.t_eval:g}", flush=True)
        return {"rows": rows}


def interaction_share(f):
    """H^2 on a grid: share of the variance that the two one-parameter effects do not explain."""
    mu = f.mean()
    resid = f - f.mean(1, keepdims=True) - f.mean(0, keepdims=True) + mu
    tot = ((f - mu) ** 2).sum()
    return float((resid ** 2).sum() / tot) if tot > 1e-12 else None


def sobol_indices(fA, fB, fAB, names, n_boot, rng):
    """First-order (Saltelli 2010) and total (Jansen) indices with bootstrap 90 % intervals."""
    def est(idx):
        a, b = fA[idx], fB[idx]
        var = np.var(np.concatenate([a, b]))
        if var < 1e-12:
            return None, None
        s1 = [float(np.mean(b * (fAB[k][idx] - a)) / var) for k in range(len(names))]
        st = [float(0.5 * np.mean((a - fAB[k][idx]) ** 2) / var) for k in range(len(names))]
        return s1, st
    N = len(fA)
    s1, st = est(np.arange(N))
    if s1 is None:
        return {"note": "no variance of this metric over the range"}
    boots = [est(rng.integers(0, N, N)) for _ in range(n_boot)]
    boots = [b for b in boots if b[0] is not None]
    lo = lambda k, j: float(np.percentile([b[j][k] for b in boots], 5))  # noqa: E731
    hi = lambda k, j: float(np.percentile([b[j][k] for b in boots], 95))  # noqa: E731
    return {n: {"S1": s1[k], "S1_ci": [lo(k, 0), hi(k, 0)], "ST": st[k], "ST_ci": [lo(k, 1), hi(k, 1)],
                "interaction": st[k] - s1[k]} for k, n in enumerate(names)}


# ---------------------------------------------------------------- summary

def summarize(st, R):
    a, S = st.a, {}
    S["setup"] = {"run": a.run, "params": st.names, "base": st.base_label, "t_eval": st.t_eval,
                  "training_cases_ended_before_t_eval": st.ended_before, "samples": a.samples, "steps": a.steps,
                  "ranges": {n: [st.space.lo[i], st.space.hi[i], "log" if st.space.log[i] else "linear"]
                             for i, n in enumerate(st.names)},
                  "model_images": st.engine.calls}
    if "oat" in R:
        eff = {}
        for n, o in R["oat"].items():
            eff[n] = {}
            for m in STAT_METRICS:
                y = np.asarray(o["stats"][m]["mean"])
                x = np.asarray(o["x"])
                xs = np.log10(x) if st.space.log[st.names.index(n)] else x
                slopes = np.abs(np.diff(y)) / np.maximum(np.abs(np.diff(xs)), 1e-12)
                rho = spearmanr(x, y).correlation if np.std(y) > 0 else 0.0
                rng, noise = float(y.max() - y.min()), float(np.mean(o["stats"][m]["std"]))
                resolved = rng > 0 and rng >= a.resolve_factor * noise
                direction = ("increases" if rho > 0.3 else "decreases" if rho < -0.3 else "flat or non-monotonic") \
                    if resolved else "unresolved"
                eff[n][m] = {"range": rng, "change": float(y[-1] - y[0]), "resolved": bool(resolved),
                             "spearman": float(rho) if np.isfinite(rho) else 0.0,
                             "direction": direction,
                             # >2: most of the change happens in one step of the sweep (threshold-like)
                             "steepness": float(slopes.max() / max(slopes.mean(), 1e-12)) if len(slopes) else None,
                             "steepest_at": float(np.sqrt(x[np.argmax(slopes)] * x[np.argmax(slopes) + 1])
                                                  if st.space.log[st.names.index(n)] else
                                                  0.5 * (x[np.argmax(slopes)] + x[np.argmax(slopes) + 1])) if len(slopes) else None,
                             "noise_std": float(np.mean(o["stats"][m]["std"]))}
        S["oat_effects"] = eff
    if "ice" in R:
        S["ice_spread"] = {n: o["spread"] for n, o in R["ice"].items()}
    if "pairs" in R:
        # H^2 is a share of the map's variance: meaningless when the map hardly varies beyond the sample spread.
        S["pair_interaction_H2"], S["pair_signal"] = {}, {}
        for k, v in R["pairs"].items():
            S["pair_interaction_H2"][k], S["pair_signal"][k] = {}, {}
            for m in STAT_METRICS:
                f = np.asarray(v["maps"][m])
                if "maps_std" in v:
                    noise = float(np.mean(v["maps_std"][m]))
                elif "oat_effects" in S:  # results from before maps_std was kept
                    noise = float(np.mean([S["oat_effects"][n][m]["noise_std"] for n in k.split("|")]))
                else:
                    noise = 0.0
                rng = float(f.max() - f.min())
                ok = rng > 0 and rng >= a.resolve_factor * noise
                S["pair_signal"][k][m] = {"range": rng, "sample_std": noise, "resolved": bool(ok)}
                S["pair_interaction_H2"][k][m] = v["H2"][m] if ok else None
    if "sobol" in R:
        S["sobol"] = R["sobol"]["indices"]
        S["sobol_N"] = R["sobol"]["N"]
    if "data" in R and R["data"]["rows"] and "oat" in R:
        rows = R["data"]["rows"]
        agree = {}
        for n in st.names:
            agree[n] = {}
            for m in STAT_METRICS:
                x = [r[n] for r in rows]
                y = [r[m] for r in rows]
                moose = float(spearmanr(x, y).correlation) if len(rows) >= 5 and np.std(y) > 0 and np.std(x) > 0 else None
                sur = S["oat_effects"][n][m]["spearman"]
                res = S["oat_effects"][n][m]["resolved"]
                agree[n][m] = {"moose_spearman": moose, "surrogate_spearman": sur, "surrogate_resolved": res,
                               "same_sign": None if moose is None or abs(moose) < 0.2 or abs(sur) < 0.3 or not res
                               else bool(np.sign(moose) == np.sign(sur))}
        S["data_vs_surrogate"] = agree
        S["data_cases"] = len(rows)
    # Rankings: by ST when available, else by the one-at-a-time range.
    rank = {}
    for m in STAT_METRICS:
        if "sobol" in S and isinstance(S["sobol"].get(m), dict) and "note" not in S["sobol"][m]:
            rank[m] = sorted(st.names, key=lambda n: -S["sobol"][m][n]["ST"])
        elif "oat_effects" in S:
            rank[m] = sorted(st.names, key=lambda n: -S["oat_effects"][n][m]["range"])
    S["ranking"] = rank
    return S


# ---------------------------------------------------------------- figures

def xscale(ax, st, n):
    if st.space.log[st.names.index(n)]:
        ax.set_xscale("log")


def fig_oat(st, R, path):
    names, mets = st.names, st.a.metrics
    fig, axes = plt.subplots(len(mets), len(names), figsize=(3.2 * len(names), 2.5 * len(mets)), squeeze=False)
    for j, n in enumerate(names):
        o = R["oat"][n]
        for i, m in enumerate(mets):
            ax = axes[i, j]
            y, s = np.asarray(o["stats"][m]["mean"]), np.asarray(o["stats"][m]["std"])
            ax.fill_between(o["x"], y - s, y + s, alpha=0.2)
            ax.plot(o["x"], y, "o-", ms=3)
            ax.axvline(st.base[n], color="0.5", ls=":", lw=1)
            xscale(ax, st, n)
            if i == len(mets) - 1:
                ax.set_xlabel(n)
            if j == 0:
                ax.set_ylabel(m)
    fig.suptitle(f"One parameter at a time (others at {st.base_label}), t = {st.t_eval:g}; band = sample std, "
                 f"dotted = base value", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_montage(st, R, path):
    names = st.names
    k = len(R["oat"][names[0]]["x"])
    fig, axes = plt.subplots(len(names), k, figsize=(1.5 * k, 1.7 * len(names)), squeeze=False)
    for i, n in enumerate(names):
        o = R["oat"][n]
        for j in range(k):
            ax = axes[i, j]
            ax.imshow(np.asarray(o["images"][j]).transpose(1, 2, 0))
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{o['x'][j]:.3g}", fontsize=7)
            if j == 0:
                ax.set_ylabel(n, fontsize=9)
    fig.suptitle(f"eta at t = {st.t_eval:g} along each sweep (first sample, red = lithium)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_ice(st, R, m, path):
    names = st.names
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.0), squeeze=False)
    for j, n in enumerate(names):
        o, ax = R["ice"][n], axes[0, j]
        c = np.asarray(o["curves"][m])
        for row in c:
            ax.plot(o["x"], row, color="tab:blue", alpha=0.35, lw=1)
        ax.plot(o["x"], c.mean(0), color="k", lw=2, label="mean (partial dependence)")
        xscale(ax, st, n)
        ax.set_xlabel(n)
        ax.set_title(f"spread {o['spread'][m]:.3g}", fontsize=8)
    axes[0, 0].set_ylabel(m)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{m}: one curve per base point (others random); non-parallel curves = coupling", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_pairs(st, R, S, m, path):
    names, d = st.names, len(st.names)
    fig, axes = plt.subplots(d, d, figsize=(2.9 * d, 2.6 * d), squeeze=False)
    for i in range(d):
        for j in range(d):
            ax = axes[i, j]
            if i == j:
                if "oat" in R:
                    o = R["oat"][names[i]]
                    ax.plot(o["x"], o["stats"][m]["mean"], "o-", ms=3)
                    xscale(ax, st, names[i])
                ax.set_title(names[i], fontsize=8)
                continue
            key = f"{names[min(i, j)]}|{names[max(i, j)]}"
            if key not in R["pairs"]:
                ax.axis("off")
                continue
            pr = R["pairs"][key]
            if i < j:  # upper triangle: the interaction share
                h = S["pair_interaction_H2"][key][m]
                ax.text(0.5, 0.5, "no resolved signal" if h is None else f"H² = {h:.2f}", ha="center", va="center",
                        fontsize=11 if h is not None else 9,
                        color="tab:red" if h is not None and h > 0.2 else "k")
                ax.axis("off")
                continue
            # lower triangle: map with x = names[j], y = names[i]
            f = np.asarray(pr["maps"][m])   # (len x of first name, len y of second name)
            xs, ys = pr["x"], pr["y"]       # first name = names[min], second = names[max]
            first, second = key.split("|")
            if first == names[j]:
                X, Y, Z = xs, ys, f.T
            else:
                X, Y, Z = ys, xs, f
            pc = ax.pcolormesh(X, Y, Z, shading="nearest", cmap="viridis")
            fig.colorbar(pc, ax=ax, fraction=0.046)
            xscale(ax, st, names[j])
            if st.space.log[i]:
                ax.set_yscale("log")
            ax.set_xlabel(names[j], fontsize=8), ax.set_ylabel(names[i], fontsize=8)
    fig.suptitle(f"{m} at t = {st.t_eval:g}: maps over pairs (others at base); upper: interaction share H² "
                 f"(red > 0.2)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_interaction_matrix(st, summary, path):
    mets, names, d = st.a.metrics, st.names, len(st.names)
    fig, axes = plt.subplots(1, len(mets), figsize=(3.3 * len(mets), 3.2), squeeze=False)
    for k, m in enumerate(mets):
        M = np.full((d, d), np.nan)
        for key, h in summary.get("pair_interaction_H2", {}).items():
            a_, b_ = key.split("|")
            i, j = names.index(a_), names.index(b_)
            M[i, j] = M[j, i] = np.nan if h[m] is None else h[m]
        if "sobol" in summary and isinstance(summary["sobol"].get(m), dict) and "note" not in summary["sobol"][m]:
            for i, n in enumerate(names):
                M[i, i] = summary["sobol"][m][n]["interaction"]
        ax = axes[0, k]
        im = ax.imshow(M, cmap="Reds", vmin=0, vmax=max(0.3, np.nanmax(M) if np.isfinite(M).any() else 0.3))
        for i in range(d):
            for j in range(d):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(d)), ax.set_xticklabels(names, rotation=45, fontsize=7)
        ax.set_yticks(range(d)), ax.set_yticklabels(names, fontsize=7)
        ax.set_title(m, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Coupling: off-diagonal = pair interaction share H² (grid at base); diagonal = ST - S1 (Sobol)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_sobol(st, summary, path):
    mets = [m for m in st.a.metrics if isinstance(summary["sobol"].get(m), dict) and "note" not in summary["sobol"][m]]
    if not mets:
        return False
    names = st.names
    fig, axes = plt.subplots(1, len(mets), figsize=(3.4 * len(mets), 3.2), squeeze=False)
    w = 0.38
    for k, m in enumerate(mets):
        ax, s = axes[0, k], summary["sobol"][m]
        x = np.arange(len(names))
        for off, key, lab in ((-w / 2, "S1", "S1 (alone)"), (w / 2, "ST", "ST (with interactions)")):
            v = np.array([s[n][key] for n in names])
            ci = np.array([s[n][key + "_ci"] for n in names])
            ax.bar(x + off, v, w, label=lab, yerr=[v - ci[:, 0], ci[:, 1] - v], capsize=2)
        ax.set_xticks(x), ax.set_xticklabels(names, rotation=45, fontsize=7)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(m, fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Global sensitivity over the training ranges (N = {summary['sobol_N']}, 90 % bootstrap intervals)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def fig_time(st, R, path):
    names, mets = st.names, st.a.metrics
    fig, axes = plt.subplots(len(mets), len(names), figsize=(3.2 * len(names), 2.4 * len(mets)), squeeze=False)
    for j, n in enumerate(names):
        o = R["time"][n]
        for i, m in enumerate(mets):
            ax = axes[i, j]
            for k, (x, lab) in enumerate(zip(o["x"], ("low", "mid", "high"))):
                y, s = np.asarray(o["stats"][m]["mean"][k]), np.asarray(o["stats"][m]["std"][k])
                ax.errorbar(st.times, y, s, marker="o", ms=3, capsize=2, label=f"{lab} {x:.3g}")
            if i == len(mets) - 1:
                ax.set_xlabel(f"time ({n} varied)")
            if j == 0:
                ax.set_ylabel(m)
            if i == 0:
                ax.legend(fontsize=6)
    fig.suptitle("Metrics against time for the low, middle and high value of each parameter (others at base)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_data(st, R, path):
    rows = R["data"]["rows"]
    if not rows:
        return False
    names, mets = st.names, st.a.metrics
    color_by = "POT_LEFT" if "POT_LEFT" in names else names[0]
    fig, axes = plt.subplots(len(mets), len(names), figsize=(3.2 * len(names), 2.5 * len(mets)), squeeze=False)
    c = [r[color_by] for r in rows]
    for j, n in enumerate(names):
        for i, m in enumerate(mets):
            ax = axes[i, j]
            sc = ax.scatter([r[n] for r in rows], [r[m] for r in rows], c=c, s=8, cmap="plasma", alpha=0.7)
            if "oat" in R:
                o = R["oat"][n]
                ax.plot(o["x"], o["stats"][m]["mean"], "k-", lw=2, label="surrogate, others at base")
            xscale(ax, st, n)
            if i == len(mets) - 1:
                ax.set_xlabel(n)
            if j == 0:
                ax.set_ylabel(m)
    axes[0, 0].legend(fontsize=6)
    fig.colorbar(sc, ax=axes, fraction=0.02, label=color_by)
    fig.suptitle(f"MOOSE cases at the frame closest to t = {st.t_eval:g} ({len(rows)} cases; all other parameters "
                 f"vary, so the scatter mixes their effects)", fontsize=9)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- Qwen and report

INTERPRET_PROMPT = """You interpret a parameter study of a diffusion-model surrogate of a phase-field simulation of lithium
dendrite growth. The JSON holds numbers computed by code: oat_effects (one parameter at a time: range, direction, steepness >
2 means threshold-like), ice_spread (how much the effect of a parameter changes with the other parameters), pair_interaction_H2
(0 = effects add up, 1 = only the combination matters), sobol (S1 = share alone, ST = share with interactions; intervals
from bootstrap), data_vs_surrogate (whether the surrogate's trend has the sign of the MOOSE cases' trend; the MOOSE trend mixes
all parameters), ranking. Metrics: front_mean (how far the deposit grew), amplitude and length_ratio (roughness of the front),
p_nonuniform / p_dendritic (share of non-uniform / dendritic samples).
Rules: every finding cites evidence keys as dot paths into the JSON (e.g. "sobol.front_mean.POT_LEFT.ST"), key only, no
values; use only keys that exist. Do not claim an interaction unless H2 or ST - S1 or ice_spread supports it; say when a
Sobol interval includes 0; flag trends where data_vs_surrogate.same_sign is false. An effect with resolved = false or
direction "unresolved" is within the sample noise: do not report its direction. H2 = null means the pair map shows no
resolved signal. Write the text in {lang}.

{evidence}
"""


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    evidence: List[str] = Field(min_length=1)


class Interpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    main_effects: List[Finding]
    couplings: List[Finding]
    surprises: List[Finding]
    caveats: List[str]
    next_experiments: List[str]
    summary: str


def run_qwen(st, summary, out):
    try:
        ans = ask_qwen(st.a, INTERPRET_PROMPT.format(lang=st.a.lang, evidence=json.dumps(tolist(summary), indent=1)),
                       [], Interpretation, os.path.join(out, "qwen_request.json"))
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        print(f"[WARN] Ollama request failed: {e}")
        return None, None
    if not ans:
        return None, None
    known = flatten(tolist(summary))
    cited = [e for f in ans.main_effects + ans.couplings + ans.surprises for e in f.evidence]
    unknown = sorted({e for e in cited if e.split("=")[0].strip().strip("'\"`") not in known})
    save_json({"interpretation": ans.model_dump(), "unknown_evidence_keys": unknown}, os.path.join(out, "qwen.json"))
    return ans, unknown


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def fmt(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}g}" if isinstance(v, float) else str(v)


def write_report(st, R, S, figs, qwen, out):
    s = S["setup"]
    L = [f"# Parameter effect study: {os.path.basename(os.path.normpath(st.a.run))}", "",
         f"Parameters: {', '.join(st.names)}; base: {s['base']}; analysis time t = {s['t_eval']:g}; "
         f"{s['samples']} images per point, {s['model_images']} images in total.",
         f"Derived parameters recomputed for every point: {', '.join(st.sur.derived) or 'none'}.", ""]
    if s["training_cases_ended_before_t_eval"] > 0.1:
        L += [f"Warning: {s['training_cases_ended_before_t_eval']:.0%} of the training cases end before t = "
              f"{s['t_eval']:g}; near their parameters the surrogate extrapolates in time.", ""]
    L += table(["parameter", "min", "max", "axis"], [[n, fmt(v[0]), fmt(v[1]), v[2]] for n, v in s["ranges"].items()]) + [""]
    if S.get("ranking"):
        L += ["## Which parameters matter", "", "Ranked by total Sobol index ST (or the one-at-a-time range):", ""]
        L += table(["metric", "ranking (most influential first)"], [[m, " > ".join(r)] for m, r in S["ranking"].items()]) + [""]
    if "sobol" in S:
        L += [f"![sobol]({figs['sobol']})" if "sobol" in figs else "", ""]
        rows = []
        for m in st.a.metrics:
            sm = S["sobol"].get(m, {})
            if "note" in sm:
                continue
            for n in st.names:
                rows.append([m, n, fmt(sm[n]["S1"]), f"[{fmt(sm[n]['S1_ci'][0])}, {fmt(sm[n]['S1_ci'][1])}]",
                             fmt(sm[n]["ST"]), fmt(sm[n]["interaction"])])
        L += table(["metric", "parameter", "S1", "S1 90 %", "ST", "ST - S1 (coupling)"], rows) + [""]
    if "oat_effects" in S:
        L += ["## Effect of each parameter alone", "", f"![oat]({figs['oat']})", "", f"![montage]({figs['montage']})", ""]
        rows = [[n, m, e["direction"], fmt(e["change"]), fmt(e["range"]), fmt(e["steepness"]), fmt(e["steepest_at"]),
                 fmt(e["noise_std"])]
                for n, em in S["oat_effects"].items() for m, e in em.items() if m in st.a.metrics]
        L += table(["parameter", "metric", "direction", "change low to high", "range", "steepness", "steepest at",
                    "sample std"], rows)
        L += ["", f"Steepness > 2: most of the change happens within one step of the sweep (threshold-like). "
                  f"An effect whose range is below {st.a.resolve_factor:g} x the sample std is 'unresolved': its "
                  f"direction and trend coefficient carry no information.", ""]
    if "ice_spread" in S or "pair_interaction_H2" in S:
        L += ["## Coupling between parameters", ""]
        if "interaction" in figs:
            L += [f"![coupling]({figs['interaction']})", ""]
        if "pair_interaction_H2" in S:
            rows = sorted(([k.replace("|", " x "), m, fmt(h[m]), fmt(S["pair_signal"][k][m]["range"]),
                            fmt(S["pair_signal"][k][m]["sample_std"])] for k, h in S["pair_interaction_H2"].items()
                           for m in st.a.metrics if h[m] is not None), key=lambda r: -float(r[2]))
            skipped = sum(h[m] is None for h in S["pair_interaction_H2"].values() for m in st.a.metrics)
            L += table(["pair", "metric", "H² (0 = additive)", "map range", "sample std"], rows[:15])
            L += ["", f"{skipped} (pair, metric) maps vary less than {st.a.resolve_factor:g} x the sample std; their H² "
                      f"is not reported (it would be the share of noise).", ""]
            L += [f"![pairs {m}]({figs['pairs_' + m]})" for m in st.a.metrics if "pairs_" + m in figs] + [""]
        if "ice_spread" in S:
            L += ["ICE curves (spread = how much the curves differ in shape; larger = stronger coupling):", ""]
            L += [f"![ice {m}]({figs['ice_' + m]})" for m in st.a.metrics if "ice_" + m in figs] + [""]
    if "time" in figs:
        L += ["## Over time", "", f"![time]({figs['time']})", ""]
    if "data_vs_surrogate" in S:
        L += ["## Check against the MOOSE cases", "", f"{S['data_cases']} cases reach t = {s['t_eval']:g}.", ""]
        rows = [[n, m, fmt(v["surrogate_spearman"]) if v.get("surrogate_resolved", True) else "unresolved",
                 fmt(v["moose_spearman"]), fmt(v["same_sign"])]
                for n, vm in S["data_vs_surrogate"].items() for m, v in vm.items() if m in st.a.metrics]
        L += table(["parameter", "metric", "surrogate trend (rho)", "MOOSE trend (rho)", "same sign"], rows)
        L += ["", "The generator samples the parameters independently, so the MOOSE trend of one parameter is its "
                  "average effect, with the others adding scatter. same sign = n/a when either trend is too weak or "
                  "the surrogate effect is unresolved.", ""]
        if "data" in figs:
            L += [f"![data]({figs['data']})", ""]
    if qwen:
        ans, unknown = qwen
        L += [f"## Interpretation by Qwen (draft, {st.a.qwen_model})", ""]
        if unknown:
            L += [f"Unknown evidence keys (claims not supported): {', '.join(unknown)}", ""]
        L += [ans.summary, ""]
        for title, items in (("Main effects", ans.main_effects), ("Couplings", ans.couplings), ("Surprises", ans.surprises)):
            L += [f"{title}:"] + [f"- {f.claim} [{', '.join(f.evidence)}]" for f in items] + [""]
        L += ["Caveats:"] + [f"- {c}" for c in ans.caveats] + ["", "Next experiments:"] + \
             [f"- {c}" for c in ans.next_experiments] + [""]
    L += ["## Caveats", "",
          "- All numbers come from the surrogate; check key trends with MOOSE runs.",
          "- Each time is generated independently; metrics are statistics over samples, not tracked fingers.",
          "- eta is decoded from images colored on their own scale; c and pot are not analyzed.",
          "- Pair maps and one-at-a-time curves hold the other parameters at the base values; Sobol indices cover "
          "the whole range, but stochastic sample noise adds to every ST.", ""]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def draw_all(st, R, S, out):
    figs = {}
    if "oat" in R:
        fig_oat(st, R, os.path.join(out, "oat.png")); figs["oat"] = "oat.png"
        fig_montage(st, R, os.path.join(out, "oat_montage.png")); figs["montage"] = "oat_montage.png"
    if "ice" in R:
        for m in st.a.metrics:
            fig_ice(st, R, m, os.path.join(out, f"ice_{m}.png")); figs[f"ice_{m}"] = f"ice_{m}.png"
    if "pairs" in R and len(st.names) >= 2:
        for m in st.a.metrics:
            fig_pairs(st, R, S, m, os.path.join(out, f"pairs_{m}.png")); figs[f"pairs_{m}"] = f"pairs_{m}.png"
    if "pairs" in R or "sobol" in R:
        fig_interaction_matrix(st, S, os.path.join(out, "coupling.png")); figs["interaction"] = "coupling.png"
    if "sobol" in R and fig_sobol(st, S, os.path.join(out, "sobol.png")):
        figs["sobol"] = "sobol.png"
    if "time" in R:
        fig_time(st, R, os.path.join(out, "time.png")); figs["time"] = "time.png"
    if "data" in R and fig_data(st, R, os.path.join(out, "data_vs_surrogate.png")):
        figs["data"] = "data_vs_surrogate.png"
    return figs


def to_arrays(x):
    """results.json lists back to arrays where the figures expect them."""
    if isinstance(x, dict):
        return {k: to_arrays(v) for k, v in x.items()}
    if isinstance(x, list) and x and isinstance(x[0], (list, int, float)) and not isinstance(x[0], bool):
        try:
            return np.asarray(x, dtype=float) if not isinstance(x[0], list) or np.asarray(x).dtype != object else x
        except (ValueError, TypeError):
            return x
    return x


def main(argv=None):
    a = parse_args(argv)
    out = a.output or os.path.join(a.run, "effect_study", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    st = Study(a)
    if a.plot_only:
        with open(os.path.join(out, "results.json")) as f:
            R = to_arrays(json.load(f))
        if "oat" in R:
            imgs = np.load(os.path.join(out, "oat_images.npz"))
            for n in R["oat"]:
                R["oat"][n]["images"] = imgs[n]
    else:
        d = len(st.names)
        est = {"oat": d * a.oat_points, "ice": d * a.ice_bases * a.oat_points, "pairs": d * (d - 1) // 2 * a.grid ** 2,
               "sobol": a.sobol_n * (d + 2), "time": d * 3 * len(st.times) / 1, "data": 0}
        n_pts = sum(v for k, v in est.items() if k in a.parts)
        print(f"parameters {st.names}; base {st.base_label}; t_eval {st.t_eval:g} "
              f"({st.ended_before:.0%} of training cases end before it)\n"
              f"about {int(n_pts)} points x {a.samples} samples x {a.steps} DDIM steps; parts {a.parts}", flush=True)
        R, t0 = {}, _time.time()
        for part in ALL_PARTS:
            if part in a.parts:
                R[part] = getattr(st, part)()
                print(f"  {part} done ({(_time.time() - t0) / 60:.1f} min)", flush=True)
        if "oat" in R:
            np.savez_compressed(os.path.join(out, "oat_images.npz"), **{n: o["images"] for n, o in R["oat"].items()})
        save_json({k: ({n: {kk: vv for kk, vv in o.items() if kk != "images"} for n, o in v.items()}
                       if k == "oat" else v) for k, v in R.items()}, os.path.join(out, "results.json"))
    S = summarize(st, R)
    save_json(S, os.path.join(out, "summary.json"))
    figs = draw_all(st, R, S, out)
    qwen = None
    if a.qwen:
        torch.cuda.empty_cache()
        ans, unknown = run_qwen(st, S, out)
        qwen = (ans, unknown) if ans else None
    write_report(st, R, S, figs, qwen, out)
    print(f"report: {os.path.join(out, 'report.md')}")


if __name__ == "__main__":
    main()
