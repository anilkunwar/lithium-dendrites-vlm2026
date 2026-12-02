#!/usr/bin/env python3
"""Check whether a trained param_diffusion model reproduces the MOOSE cases, with Qwen reading the results.

The model maps (parameters, time) to the step0 images, and the simulations contain random noise, so
it is judged statistically: for each held-out case and each selected frame time, --samples images
are generated from the case's parameters and their eta (decoded from the jet colors, relative to
each image's own color scale, as step0 draws them) is measured with step1's front metrics and classes.

Numerical checks (pass/fail decided by code, thresholds below):
  class_agreement     majority class of the samples at the case's last selected time equals the MOOSE class
  seed_ratio_<m>      surrogate error / error expected from the noise alone. The noise level comes from
                      MOOSE cases that share all parameters except the seed (--seed-keys); for a perfect
                      surrogate the ratio is about 1. Not evaluated without such replicate cases.
  coverage_<m>        fraction of frames whose MOOSE value lies in the central --interval of the samples
  front_monotonic     every time is generated independently, so nothing forces the front to advance;
                      fraction of consecutive selected times at which the samples' mean front does not
                      move back by more than --front-tol
  sweep_direction     optional (--sweep): the surrogate's trend of a metric along one independent
                      parameter has the sign of the MOOSE trend across cases (Spearman; the MOOSE trend is
                      confounded by the other parameters, so it is a reference only)
Image metrics of param_diffusion (rmse/psnr per variable, eta_iou, front_err) are reported, not judged.
The trusted time range is the fraction of each case's duration before the median front error exceeds
--time-tol. c and pot images are relative to their own color scales, so no conservation check is possible.

Qwen (Ollama) then reads the results:
  compare   per case, MOOSE and surrogate eta images side by side; the answers (morphology, ahead/behind,
            rougher/smoother, detached fragments) are checked against the metrics
  blind     per case, one MOOSE row and one surrogate row in random order; Qwen picks the simulation
  verdict   Qwen reviews the numbers and figure; pass/fail stays with the code, cited evidence keys and
            the overall rating are checked

Run from param_diffusion/:
python validate_surrogate.py --run runs/base
python validate_surrogate.py --run runs/base --samples 8 --max-times 10 --sweep POT_LEFT
python validate_surrogate.py --run runs/base --no-qwen
python validate_surrogate.py --run runs/base --qwen-only   # redo the Qwen part on saved results
"""

from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import math
import os
import random
import urllib.error
import urllib.request
from typing import List, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy.stats import spearmanr

from data import discover_cases, frame_times, load_case
from metrics import field_metrics
from surrogate import CLASSES, METRICS, Surrogate, morphology, onset, save_json, tolist

KEY_METRICS = ("front_mean", "amplitude")
SWEEP_METRICS = ("front_mean", "amplitude", "length_ratio")
MORPH_TO_CLASS = {"uniform": "uniform", "wavy": "transitional", "dendritic": "dendritic"}
TIME_BINS = 10  # bins of t / (case's last time) for the error against time


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="training output folder")
    p.add_argument("--model", default="best_model", help="best_model, final_model, or a model folder")
    p.add_argument("--data", help="data root (default: the one used in training)")
    p.add_argument("--template", help="MOOSE template for the derived parameters (default: phase-field-model/template.i)")
    p.add_argument("--cases", nargs="*", help="cases to test (default: the run's validation cases)")
    p.add_argument("--max-times", type=int, default=10, help="frame times per case, evenly spaced, last included")
    p.add_argument("--samples", type=int, default=8, help="generated images per (case, time)")
    p.add_argument("--steps", type=int, default=50, help="DDIM steps")
    p.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance (1 = off)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threshold", type=float, default=0.5, help="eta threshold for the deposit")
    p.add_argument("--interval", type=float, default=0.9, help="central sample interval for coverage")
    p.add_argument("--seed-keys", nargs="*", default=["seed", "SEED"],
                   help="params.json keys ignored when grouping replicate cases")
    p.add_argument("--max-seed-groups", type=int, default=30)
    p.add_argument("--sweep", nargs="*", default=[], metavar="PARAM", help="independent parameters for the direction check")
    p.add_argument("--sweep-points", type=int, default=7)
    p.add_argument("--sweep-cases", type=int, default=3)
    p.add_argument("--sweep-samples", type=int, default=4)
    p.add_argument("--rho-min", type=float, default=0.3, help="|Spearman| below this is inconclusive")
    p.add_argument("--pass-class", type=float, default=0.9)
    p.add_argument("--pass-ratio", type=float, default=1.5)
    p.add_argument("--pass-coverage", type=float, default=0.8)
    p.add_argument("--pass-monotonic", type=float, default=0.9)
    p.add_argument("--time-tol", type=float, default=0.05, help="front error (fraction of width) for the trusted time range")
    p.add_argument("--front-tol", type=float, default=0.03,
                   help="front difference counted as ahead/behind (Qwen check) or as moving back (monotonic)")
    p.add_argument("--amp-tol", type=float, default=0.02, help="amplitude difference counted as rougher/smoother")
    p.add_argument("--no-qwen", action="store_true")
    p.add_argument("--qwen-only", action="store_true", help="skip generation and reuse saved results")
    p.add_argument("--report-only", action="store_true",
                   help="redraw the class-error map and rewrite report.md from saved results (no generation, no Qwen)")
    p.add_argument("--map-params", nargs=2, default=["POT_LEFT", "Noise"], metavar=("X", "Y"),
                   help="parameters of the class-error map")
    p.add_argument("--map-bins", type=int, default=7, help="bins of the first map parameter for the error rate")
    p.add_argument("--qwen-model", default="qwen3-vl:30b-a3b-instruct",
                   help="Ollama vision model (instruct build; e.g. qwen3-vl:32b-instruct, qwen3-vl:235b-a22b-instruct)")
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--qwen-rows", type=int, default=2, help="surrogate samples shown to Qwen")
    p.add_argument("--panel-frames", type=int, default=5, help="times shown to Qwen")
    p.add_argument("--lang", default="English", help="language of Qwen's text fields")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--output", help="default: <run>/validation")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


# ---------------------------------------------------------------- per case

def series(etas, a):
    """(T, H, W) eta -> {metric: (T,) array, 'class': [T]}."""
    rows = [morphology(e, a.threshold) for e in etas]
    out = {k: np.array([r[k] for r in rows]) for k in METRICS}
    out["class"] = [r["class"] for r in rows]
    return out


def majority(classes):
    return collections.Counter(classes).most_common(1)[0][0]


def evaluate_case(name, case_dir, sur, a, out_dir):
    frames, times, params = load_case(case_dir, sur.size, sur.variables)
    if len(times) < 2:
        print(f"[WARN] {name}: fewer than 2 frames; skipped")
        return None
    idx = np.unique(np.linspace(0, len(times) - 1, min(a.max_times, len(times))).round().astype(int))
    t = times[idx]
    ref = frames[torch.as_tensor(idx)]                                  # (T, 3V, H, W)
    gen = sur.generate(params, t.tolist(), a.samples, a.steps, a.guidance, a.seed, a.batch_size)  # (S, T, ...)
    g = series(sur.eta(ref), a)
    gen_eta = sur.eta(gen)                                              # (S, T, H, W)
    preds = [series(e, a) for e in gen_eta]

    lo_q, hi_q = (1 - a.interval) / 2, (1 + a.interval) / 2
    per_metric = {}
    for k in METRICS:
        P = np.stack([p[k] for p in preds])  # (S, T)
        mean = P.mean(0)
        lo, hi = np.quantile(P, [lo_q, hi_q], axis=0)
        per_metric[k] = {"gt": g[k], "mean": mean, "std": P.std(0), "lo": lo, "hi": hi,
                         "abs_err": np.abs(mean - g[k]), "covered": (g[k] >= lo) & (g[k] <= hi)}
    fm = per_metric["front_mean"]["mean"]
    monotonic = float(np.mean(np.diff(fm) >= -a.front_tol)) if len(fm) > 1 else None
    S, T = gen.shape[:2]
    img = field_metrics(gen.reshape(S * T, *gen.shape[2:]), ref[None].expand(S, *ref.shape).reshape(S * T, *ref.shape[1:]),
                        sur.variables, a.threshold)
    img = {k: float(v.mean()) for k, v in img.items()}

    final_classes = [p["class"][-1] for p in preds]
    per_time_major = [majority([p["class"][i] for p in preds]) for i in range(T)]
    gt_onset, pred_onset = onset(g["class"], t), onset(per_time_major, t)
    result = {
        "case": name, "role": "val" if name in sur.split.get("val", {}) else
                              "train" if name in sur.split.get("train", {}) else "unseen",
        "times": t, "u": t / t[-1] if t[-1] > 0 else t, "params": params,
        "metrics": per_metric, "image_metrics": img, "front_monotonic": monotonic,
        "gt_class": g["class"][-1], "sample_classes": final_classes, "majority_class": majority(final_classes),
        "class_agree": majority(final_classes) == g["class"][-1],
        "sample_class_agree": float(np.mean([c == g["class"][-1] for c in final_classes])),
        "gt_classes": g["class"], "majority_classes": per_time_major,
        "gt_onset": gt_onset, "pred_onset": pred_onset,
        "onset_abs_err": abs(pred_onset - gt_onset) if gt_onset is not None and pred_onset is not None else None,
        "final_front_diff": float(per_metric["front_mean"]["mean"][-1] - g["front_mean"][-1]),
        "final_amp_diff": float(per_metric["amplitude"]["mean"][-1] - g["amplitude"][-1]),
        "max_sample_detached": float(max(p["detached_area"][-1] for p in preds)),
        "gt_detached": float(g["detached_area"][-1]),
    }
    plot_case(result, os.path.join(out_dir, f"{name}_curves.png"))
    # eta images for Qwen (uint8 RGB), evenly spaced over the selected times.
    pi = np.unique(np.linspace(0, T - 1, min(a.panel_frames, T)).round().astype(int))
    to8 = lambda x: (sur.eta_rgb(x).numpy() * 255).round().astype(np.uint8)  # noqa: E731
    ti = torch.as_tensor(pi)
    np.savez_compressed(os.path.join(out_dir, f"{name}_panel.npz"), times=t[pi], gt=to8(ref[ti]),
                        samples=to8(gen[:max(a.qwen_rows, 1)][:, ti]))
    save_json(result, os.path.join(out_dir, f"{name}.json"))
    print(f"{name} ({result['role']}): class {g['class'][-1]} vs samples {final_classes}; "
          f"final front diff {result['final_front_diff']:+.3f}; eta_iou {img.get('eta_iou', float('nan')):.3f}")
    return result


# ---------------------------------------------------------------- noise floor and sweep

def seed_floor(sur, a):
    """Noise level per metric from MOOSE cases that differ only in the seed: sigma ~ median|a-b|/sqrt(2)."""
    try:
        dirs = discover_cases(sur.data, variables=["eta"])
    except FileNotFoundError as e:
        return {"groups": 0, "note": f"not evaluated: {e}"}
    groups = collections.defaultdict(list)
    for n, d in dirs.items():
        p = sur.case_params(d)
        key = tuple(sorted((k, float(f"{v:.6g}")) for k, v in p.items() if k not in set(a.seed_keys)))
        groups[key].append(n)
    groups = [g for g in groups.values() if len(g) >= 2][:a.max_seed_groups]
    if not groups:
        return {"groups": 0, "note": "no MOOSE cases share all parameters except the seed"}
    diffs = collections.defaultdict(list)
    for g in groups:
        curves = {}
        for n in g:
            frames, times, _ = load_case(dirs[n], sur.size, ["eta"])
            curves[n] = (times, series(sur.eta(frames), a))
        for x, y in ((x, y) for i, x in enumerate(g) for y in g[i + 1:]):
            (tx, sx), (ty, sy) = curves[x], curves[y]
            common = tx[(tx >= ty[0]) & (tx <= ty[-1])]
            for k in METRICS:
                diffs[k].extend(np.abs(np.interp(common, tx, sx[k]) - np.interp(common, ty, sy[k])).tolist())
    sigma = {k: float(np.median(v) / math.sqrt(2)) for k, v in diffs.items() if v}
    return {"groups": len(groups), "pairs": sum(len(g) * (len(g) - 1) // 2 for g in groups), "sigma": sigma}


def sweep(param, results, sur, a, out_dir):
    if param not in sur.independent:
        raise ValueError(f"--sweep {param}: choose an independent parameter: {sur.independent}")
    dirs = discover_cases(sur.data, variables=["eta"])
    train = [n for n in sur.split.get("train", {}) if n in dirs]
    vals = np.array([sur.case_params(dirs[n])[param] for n in train])
    lo, hi = float(vals.min()), float(vals.max())
    log = param in sur.cond.log and lo > 0
    values = np.geomspace(lo, hi, a.sweep_points) if log else np.linspace(lo, hi, a.sweep_points)
    chosen = results[:a.sweep_cases]
    t_ref = min(float(r["times"][-1]) for r in chosen)

    curves = []
    for r in chosen:
        rows = []
        for v in values:
            p = sur.complete(r["params"], {param: float(v)})
            gen = sur.generate(p, [t_ref], a.sweep_samples, a.steps, a.guidance, a.seed, a.batch_size)
            ms = [morphology(e, a.threshold) for e in sur.eta(gen[:, 0])]
            rows.append({k: float(np.mean([m[k] for m in ms])) for k in SWEEP_METRICS})
        curves.append({"case": r["case"], "curve": {k: [row[k] for row in rows] for k in SWEEP_METRICS}})

    # MOOSE reference: rank correlation across all cases at the frame closest to t_ref (confounded).
    ref_p, ref_m = [], collections.defaultdict(list)
    for n, d in dirs.items():
        _, times = frame_times(d, ["eta"])
        if not len(times) or times.max() < t_ref:
            continue
        eta = sur.reference_eta(d, float(times[np.argmin(np.abs(times - t_ref))]))
        m = morphology(eta, a.threshold)
        ref_p.append(sur.case_params(d)[param])
        for k in SWEEP_METRICS:
            ref_m[k].append(m[k])

    def rho(x, y):
        return float(spearmanr(x, y).correlation) if len(x) >= 5 and np.std(x) > 0 and np.std(y) > 0 else None

    checks = {}
    for k in SWEEP_METRICS:
        moose = rho(ref_p, ref_m[k])
        for c in curves:
            sur_rho = rho(values, c["curve"][k])
            if moose is None or sur_rho is None or abs(moose) < a.rho_min or abs(sur_rho) < a.rho_min:
                agree = None
            else:
                agree = bool(np.sign(moose) == np.sign(sur_rho))
            checks[f"{c['case']}:{k}"] = {"surrogate_rho": sur_rho, "moose_rho": moose, "agree": agree}
    out = {"param": param, "values": values, "t_ref": t_ref, "moose_cases": len(ref_p), "curves": curves,
           "checks": checks, "note": "derived parameters recomputed for every value"}
    save_json(out, os.path.join(out_dir, f"sweep_{param}.json"))
    fig, axes = plt.subplots(1, len(SWEEP_METRICS), figsize=(4.2 * len(SWEEP_METRICS), 3.4))
    for ax, k in zip(axes, SWEEP_METRICS):
        for c in curves:
            ax.plot(values, c["curve"][k], "o-", label=c["case"])
        ax.set_xlabel(param), ax.set_title(f"{k} at t={t_ref:g}")
        if log:
            ax.set_xscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"sweep_{param}.png"), dpi=120)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- summary

def summarize(results, floor, sweeps, a):
    S = a.samples
    crit = {}

    def add(name, value, threshold, ok):
        crit[name] = {"value": value, "threshold": threshold, "passed": None if value is None else bool(ok)}

    agree = float(np.mean([r["class_agree"] for r in results]))
    add("class_agreement", agree, f">= {a.pass_class}", agree >= a.pass_class)
    for k in KEY_METRICS:
        err = float(np.median(np.concatenate([r["metrics"][k]["abs_err"] for r in results])))
        sigma = (floor.get("sigma") or {}).get(k)
        ratio = err / (sigma * math.sqrt(1 + 1 / S)) if sigma else None
        add(f"seed_ratio_{k}", ratio, f"<= {a.pass_ratio}", ratio is not None and ratio <= a.pass_ratio)
        cov = float(np.mean(np.concatenate([r["metrics"][k]["covered"] for r in results])))
        add(f"coverage_{k}", cov, f">= {a.pass_coverage} (interval {a.interval}, {S} samples)", cov >= a.pass_coverage)
    mono = [r["front_monotonic"] for r in results if r["front_monotonic"] is not None]
    mono_v = float(np.mean(mono)) if mono else None
    add("front_monotonic", mono_v, f">= {a.pass_monotonic}", mono_v is not None and mono_v >= a.pass_monotonic)
    votes = [c["agree"] for s in sweeps for c in s["checks"].values() if c["agree"] is not None]
    add("sweep_direction", float(np.mean(votes)) if votes else None, "== 1.0", votes and all(votes))

    # Front error against the fraction of each case's duration.
    bins = collections.defaultdict(list)
    for r in results:
        for u, e in zip(r["u"], r["metrics"]["front_mean"]["abs_err"]):
            bins[min(int(u * TIME_BINS), TIME_BINS - 1)].append(e)
    time_err = {f"{b / TIME_BINS:.1f}-{(b + 1) / TIME_BINS:.1f}": float(np.median(v)) for b, v in sorted(bins.items())}
    trusted = 0.0
    for b in range(TIME_BINS):
        if b in bins and np.median(bins[b]) > a.time_tol:
            break
        trusted = (b + 1) / TIME_BINS
    confusion = {g: {p: sum(r["gt_class"] == g and r["majority_class"] == p for r in results) for p in CLASSES}
                 for g in CLASSES}
    onset_err = [r["onset_abs_err"] for r in results if r["onset_abs_err"] is not None]
    img_keys = sorted({k for r in results for k in r["image_metrics"]})
    return {
        "run": a.run, "cases": [r["case"] for r in results], "samples": S, "guidance": a.guidance,
        "roles": dict(collections.Counter(r["role"] for r in results)),
        "criteria": crit, "trusted_time_fraction": trusted, "front_error_by_time_fraction": time_err,
        "confusion": confusion, "onset_abs_err_mean": float(np.mean(onset_err)) if onset_err else None,
        "image_metrics": {k: float(np.mean([r["image_metrics"][k] for r in results if k in r["image_metrics"]]))
                          for k in img_keys},
        "seed_floor": floor, "sweeps": [{"param": s["param"], "t_ref": s["t_ref"], "checks": s["checks"]} for s in sweeps],
        "per_case": {r["case"]: {"role": r["role"], "gt_class": r["gt_class"], "sample_classes": r["sample_classes"],
                                 "final_front_diff": r["final_front_diff"], "final_amp_diff": r["final_amp_diff"],
                                 "front_monotonic": r["front_monotonic"], "onset_abs_err": r["onset_abs_err"],
                                 "eta_iou": r["image_metrics"].get("eta_iou")} for r in results},
    }


def plot_case(r, path):
    keys = ("front_mean", "amplitude", "length_ratio")
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.2))
    t = r["times"]
    for ax, k in zip(axes, keys):
        m = r["metrics"][k]
        ax.fill_between(t, m["lo"], m["hi"], color="tab:red", alpha=0.2, label="surrogate interval")
        ax.plot(t, m["mean"], "r--o", ms=3, label="surrogate mean")
        ax.plot(t, m["gt"], "k-o", ms=3, label="MOOSE")
        ax.set_title(k), ax.set_xlabel("time")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{r['case']} ({r['role']}): MOOSE {r['gt_class']}, samples {', '.join(r['sample_classes'])}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


CLASS_SHORT = {"uniform": "u", "transitional": "t", "dendritic": "d", "none": "n"}
CLASS_MARKER = {"uniform": "o", "transitional": "s", "dendritic": "^", "none": "x"}
CLASS_ORDER = {"uniform": 0, "transitional": 1, "dendritic": 2}


def class_errors(results, a):
    """Where the class at the last time is wrong: per case in the plane of --map-params, by bins of the first one,
    and by kind of error (adjacent classes, e.g. transitional -> dendritic, or two steps apart)."""
    px, py = a.map_params
    rows = [{"case": r["case"], "x": r["params"].get(px), "y": r["params"].get(py), "gt": r["gt_class"],
             "pred": r["majority_class"], "ok": r["gt_class"] == r["majority_class"], "samples": r["sample_classes"]}
            for r in results]
    xs = np.array([row["x"] for row in rows if row["x"] is not None], dtype=float)
    by_bin = []
    if len(xs):
        edges = np.linspace(xs.min(), xs.max(), a.map_bins + 1)
        for i in range(a.map_bins):
            inside = [row for row in rows if row["x"] is not None and
                      (edges[i] <= row["x"] < edges[i + 1] or (i == a.map_bins - 1 and row["x"] == edges[-1]))]
            by_bin.append({"range": [float(edges[i]), float(edges[i + 1])], "cases": len(inside),
                           "errors": sum(not row["ok"] for row in inside)})
    wrong = [row for row in rows if not row["ok"]]
    steps = [abs(CLASS_ORDER[w["gt"]] - CLASS_ORDER[w["pred"]]) if w["gt"] in CLASS_ORDER and w["pred"] in CLASS_ORDER
             else None for w in wrong]
    return {"params": [px, py], "cases": rows, "by_bin": by_bin, "errors": len(wrong), "total": len(rows),
            "error_types": dict(collections.Counter(f"{w['gt']} -> {w['pred']}" for w in wrong)),
            "adjacent_share": float(np.mean([s_ == 1 for s_ in steps])) if wrong else None,
            "note": "adjacent = one class apart (uniform-transitional or transitional-dendritic)"}


def plot_class_errors(ce, path):
    px, py = ce["params"]
    rows = ce["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    for cls, mk in CLASS_MARKER.items():
        for ok, col in ((True, "tab:green"), (False, "tab:red")):
            sel = [r for r in rows if r["gt"] == cls and r["ok"] == ok and r["x"] is not None]
            if sel:
                ax.scatter([r["x"] for r in sel], [r["y"] if r["y"] is not None else 0 for r in sel], marker=mk,
                           c=col, s=55 if not ok else 30, edgecolors="k", linewidths=0.4,
                           label=f"MOOSE {cls}, {'right' if ok else 'wrong'}")
    for r in rows:
        if not r["ok"] and r["x"] is not None:
            ax.annotate(f"{CLASS_SHORT.get(r['gt'], '?')}->{CLASS_SHORT.get(r['pred'], '?')}",
                        (r["x"], r["y"] if r["y"] is not None else 0), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel(px), ax.set_ylabel(py)
    ax.set_title(f"class at the last time: {ce['errors']} of {ce['total']} wrong (label: MOOSE -> surrogate)", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    ax = axes[1]
    if ce["by_bin"]:
        mids = [0.5 * (b["range"][0] + b["range"][1]) for b in ce["by_bin"]]
        rate = [b["errors"] / b["cases"] if b["cases"] else 0 for b in ce["by_bin"]]
        width = 0.9 * (ce["by_bin"][0]["range"][1] - ce["by_bin"][0]["range"][0])
        ax.bar(mids, rate, width=width, color="tab:red", alpha=0.7)
        for m_, r_, b in zip(mids, rate, ce["by_bin"]):
            ax.text(m_, r_ + 0.02, f"{b['errors']}/{b['cases']}", ha="center", fontsize=8)
        ax.set_ylim(0, 1.1)
    ax.set_xlabel(px), ax.set_ylabel("share of cases with the wrong class")
    types = ", ".join(f"{k}: {v}" for k, v in sorted(ce["error_types"].items(), key=lambda kv: -kv[1]))
    ax.set_title(f"error rate by {px}\n{types}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_summary(summary, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    te = summary["front_error_by_time_fraction"]
    axes[0].bar(list(te), list(te.values()), color="tab:blue")
    axes[0].axhline(summary.get("time_tol", 0.05), color="k", ls=":")
    axes[0].set_xlabel("t / case duration"), axes[0].set_title("median front error")
    axes[0].tick_params(axis="x", labelsize=7, rotation=45)
    crit = summary["criteria"]
    names = [n for n in crit if crit[n]["value"] is not None]
    axes[1].barh(names, [crit[n]["value"] for n in names],
                 color=["tab:green" if crit[n]["passed"] else "tab:red" for n in names])
    axes[1].set_title("criteria (green = passed)"), axes[1].tick_params(axis="y", labelsize=8)
    M = np.array([[summary["confusion"][g][p] for p in CLASSES] for g in CLASSES])
    axes[2].imshow(M, cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            axes[2].text(j, i, str(M[i, j]), ha="center", va="center")
    axes[2].set_xticks(range(len(CLASSES))), axes[2].set_xticklabels(CLASSES, fontsize=8)
    axes[2].set_yticks(range(len(CLASSES))), axes[2].set_yticklabels(CLASSES, fontsize=8)
    axes[2].set_xlabel("surrogate (majority)"), axes[2].set_ylabel("MOOSE"), axes[2].set_title("class at last time")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- Qwen

CONVENTIONS = """Each panel shows the order parameter eta of a phase-field model of lithium electrodeposition in the jet
colormap: red = lithium metal (eta = 1), blue = electrolyte (eta = 0). Every panel is colored on its own scale, so faint
stripes or noise in a nearly uniform field are image artifacts, not morphology. x points right, y up; the lithium
deposit grows from the left edge toward the right. Columns are times t = {times} (simulation units)."""

COMPARE_PROMPT = """You are checking a neural-network surrogate of a numerical simulation.
""" + CONVENTIONS + """
Row "MOOSE" is the reference numerical simulation. Rows {rows} are independent samples of the surrogate for the same
parameters and times. The surrogate generates every time separately, so a finger need not persist from one column to
the next within a surrogate row. The simulation contains random noise, so the surrogate should match the reference
statistically (how far the deposit has grown, front shape, amount of branching), not pixel by pixel.
Answer only from the image, in the JSON format given. Write the text fields in {lang}.
1. morphology_moose: the last MOOSE frame is uniform (flat front), wavy (undulating, no fingers) or dendritic (clear fingers or branches).
2. morphology_surrogate: the same for the last frame of each surrogate row, in row order ({nrows} values).
3. same_morphology: whether the surrogate rows show the same kind of morphology as MOOSE.
4. differences: systematic differences of the surrogate from MOOSE at the last time, chosen from the allowed values
   (front_ahead / front_behind: the deposit reaches further / less far to the right; rougher / smoother: the front varies
   more / less across y); empty list if there are none.
5. artifacts: visual problems in the surrogate rows that a physical simulation would not show (blur, checkerboard,
   speckle noise, floating fragments, color bands); empty list if none.
6. similarity: 1 (unrelated) to 5 (the same kind of morphology at every time).
7. evidence: one sentence per column about what you see, naming the time.
8. summary: two or three sentences. Describe only what is visible; do not estimate numbers.
"""

BLIND_PROMPT = CONVENTIONS + """
The image has two rows, A and B, showing the same times. One row comes from a numerical (finite-element) simulation, the
other was generated by a neural network that imitates it. Decide which row is the numerical simulation.
Answer in the JSON format given; write the reason in {lang}.
"""

VERDICT_PROMPT = """You review the validation of a diffusion-model surrogate that maps simulation parameters and time to
images of a phase-field simulation of lithium dendrite growth. The JSON below holds the results computed by code; the
figure shows (left) the front error against the fraction of each case's duration, (middle) the criteria, green = passed,
and (right) the morphology classes at the last time.
Rules:
- The pass/fail of every criterion was computed by code and is final. A criterion with passed = null was not evaluated.
- overall: "reliable" only if every evaluated criterion passed; "not_reliable" if class_agreement or a seed_ratio failed;
  otherwise "reliable_with_limits".
- Every finding must cite evidence keys, written as paths into the JSON with dots, e.g. "criteria.class_agreement" or
  "per_case.case_005.final_front_diff". Write only the key, without its value. Use only keys that exist.
- qwen_reading holds how often your own reading of the images agreed with the metrics, and the blind test accuracy;
  take it into account when weighing visual statements.
- failure_modes: where and how the surrogate fails (cases, classes, times). recommendations: concrete next steps.
Write the text fields in {lang}.

{evidence}
"""

Morph = Literal["uniform", "wavy", "dendritic"]
Diff = Literal["front_ahead", "front_behind", "rougher", "smoother", "more_branches", "fewer_branches",
               "detached_fragments", "blurred_interface", "other"]


class CompareReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    morphology_moose: Morph
    morphology_surrogate: List[Morph]
    same_morphology: bool
    differences: List[Diff]
    artifacts: List[str]
    similarity: int = Field(ge=1, le=5)
    evidence: List[str] = Field(min_length=1)
    summary: str


class BlindReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    simulation_row: Literal["A", "B"]
    confidence: int = Field(ge=1, le=5)
    reason: str


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    evidence: List[str] = Field(min_length=1)


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    overall: Literal["reliable", "reliable_with_limits", "not_reliable"]
    findings: List[Finding] = Field(min_length=1)
    failure_modes: List[str]
    recommendations: List[str]
    summary: str


def ask_qwen(a, prompt, images, schema_cls, record_path):
    """One Ollama chat request with a JSON schema; returns the validated answer or None."""
    body = {"model": a.qwen_model, "stream": False, "format": schema_cls.model_json_schema(),
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(i).decode() for i in images]}],
            "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 4096}}
    req = urllib.request.Request(f"{a.host}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        raw = json.loads(r.read())
    content = raw.get("message", {}).get("content", "")
    try:
        answer, error = schema_cls.model_validate_json(content), None
    except ValidationError as e:
        answer, error = None, str(e)
    save_json({"model": a.qwen_model, "prompt": prompt, "raw": content, "error": error,
               "answer": answer.model_dump() if answer else None}, record_path)
    return answer


def rgb_panel(rows, labels, times):
    """PNG bytes: one row per sequence of (3, H, W) uint8 RGB images."""
    n = len(times)
    fig, axes = plt.subplots(len(rows), n, figsize=(1.9 * n + 0.6, 1.9 * len(rows)), squeeze=False)
    for r, (seq, lab) in enumerate(zip(rows, labels)):
        for j in range(n):
            ax = axes[r, j]
            ax.imshow(np.asarray(seq[j]).transpose(1, 2, 0))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(f"t={times[j]:g}", fontsize=9)
            if j == 0:
                ax.set_ylabel(lab, fontsize=10)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return buf.getvalue()


def check_compare(rep, r, a):
    """Agreement of Qwen's answers with the metrics."""
    out = {}
    if r["gt_class"] != "none":
        out["morphology_moose"] = MORPH_TO_CLASS[rep.morphology_moose] == r["gt_class"]
    shown = r["sample_classes"][:len(rep.morphology_surrogate)]
    if len(rep.morphology_surrogate) == min(a.qwen_rows, len(r["sample_classes"])):
        out["morphology_surrogate"] = all(MORPH_TO_CLASS[m] == c for m, c in zip(rep.morphology_surrogate, shown))
    d = set(rep.differences)
    fd, ad = r["final_front_diff"], r["final_amp_diff"]
    out["front_ahead"] = ("front_ahead" in d) == (fd > a.front_tol)
    out["front_behind"] = ("front_behind" in d) == (fd < -a.front_tol)
    out["rougher"] = ("rougher" in d) == (ad > a.amp_tol)
    out["smoother"] = ("smoother" in d) == (ad < -a.amp_tol)
    out["detached_fragments"] = ("detached_fragments" in d) == (r["max_sample_detached"] > 0.01 >= r["gt_detached"])
    return out


def flatten(d, prefix=""):
    keys = set()
    for k, v in d.items():
        p = f"{prefix}{k}"
        keys.add(p)
        if isinstance(v, dict):
            keys |= flatten(v, p + ".")
    return keys


def run_qwen(results, summary, a, out_dir):
    case_dir, qdir = os.path.join(out_dir, "cases"), os.path.join(out_dir, "qwen")
    os.makedirs(qdir, exist_ok=True)
    checks, blind = {}, {}
    try:
        for i, r in enumerate(results):
            p = np.load(os.path.join(case_dir, f"{r['case']}_panel.npz"))
            times, gt, samples = p["times"], p["gt"], p["samples"]
            k = min(a.qwen_rows, len(samples))
            rows = [f"S{j + 1}" for j in range(k)]
            img = rgb_panel([gt, *samples[:k]], ["MOOSE", *rows], times)
            with open(os.path.join(qdir, f"{r['case']}_compare.png"), "wb") as f:
                f.write(img)
            tstr = ", ".join(f"{t:g}" for t in times)
            rep = ask_qwen(a, COMPARE_PROMPT.format(times=tstr, rows=", ".join(rows), nrows=k, lang=a.lang), [img],
                           CompareReport, os.path.join(qdir, f"{r['case']}_compare.json"))
            if rep:
                checks[r["case"]] = check_compare(rep, r, a)

            flip = random.Random(f"{a.seed}:{r['case']}").random() < 0.5  # True: the simulation is row B
            img = rgb_panel([samples[0], gt] if flip else [gt, samples[0]], ["A", "B"], times)
            with open(os.path.join(qdir, f"{r['case']}_blind.png"), "wb") as f:
                f.write(img)
            rep = ask_qwen(a, BLIND_PROMPT.format(times=tstr, lang=a.lang), [img], BlindReport,
                           os.path.join(qdir, f"{r['case']}_blind.json"))
            if rep:
                truth = "B" if flip else "A"
                blind[r["case"]] = {"answer": rep.simulation_row, "truth": truth,
                                    "correct": rep.simulation_row == truth, "confidence": rep.confidence}
            print(f"qwen {i + 1}/{len(results)} {r['case']}: compare {checks.get(r['case'])}, blind {blind.get(r['case'])}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        print(f"[WARN] Ollama request failed ({e}); is `ollama serve` running with {a.qwen_model}? "
              f"Numerical results are kept; rerun with --qwen-only.")
        return None

    votes = collections.defaultdict(list)
    for c in checks.values():
        for k, v in c.items():
            votes[k].append(v)
    reading = {
        "metric_agreement": {k: float(np.mean(v)) for k, v in votes.items()},
        "metric_agreement_overall": float(np.mean([x for v in votes.values() for x in v])) if votes else None,
        "blind_accuracy": float(np.mean([b["correct"] for b in blind.values()])) if blind else None,
        "blind_cases": len(blind), "compare_cases": len(checks),
        "note": "blind accuracy near 0.5 means Qwen cannot tell the surrogate from MOOSE",
    }
    save_json({"reading": reading, "per_case": checks, "blind": blind}, os.path.join(qdir, "reading_checks.json"))

    # Keep the request short: per-case rows only for the worst cases.
    per_case = summary["per_case"]
    worst = sorted(per_case, key=lambda n: (per_case[n]["sample_classes"].count(per_case[n]["gt_class"]),
                                            -abs(per_case[n]["final_front_diff"])))[:20]
    evidence = {**{k: v for k, v in summary.items() if k not in ("per_case", "class_errors")},
                "per_case": {n: per_case[n] for n in worst}, "qwen_reading": reading}
    if summary.get("class_errors"):
        evidence["class_errors"] = {k: v for k, v in summary["class_errors"].items() if k != "cases"}
    with open(os.path.join(out_dir, "summary.png"), "rb") as f:
        fig = f.read()
    verdict = review = None
    try:
        verdict = ask_qwen(a, VERDICT_PROMPT.format(lang=a.lang, evidence=json.dumps(tolist(evidence), indent=1)),
                           [fig], Verdict, os.path.join(qdir, "verdict_request.json"))
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        print(f"[WARN] verdict request failed: {e}")
    if verdict:
        known = flatten(tolist(evidence))
        # Qwen sometimes writes "key = value"; the key is the part before "=".
        unknown = sorted({e for f in verdict.findings for e in f.evidence
                          if e.split("=")[0].strip().strip("'\"`") not in known})
        crit = summary["criteria"]
        evaluated = [c for c in crit.values() if c["passed"] is not None]
        if all(c["passed"] for c in evaluated):
            expected = "reliable"
        elif any(crit[n]["passed"] is False for n in crit if n == "class_agreement" or n.startswith("seed_ratio")):
            expected = "not_reliable"
        else:
            expected = "reliable_with_limits"
        review = {"unknown_evidence_keys": unknown, "expected_overall": expected,
                  "overall_consistent": verdict.overall == expected}
        save_json({"verdict": verdict.model_dump(), "review": review}, os.path.join(qdir, "verdict.json"))
    write_report(summary, reading, verdict, review, a, out_dir)
    return reading


def write_report(summary, reading, verdict, review, a, out_dir):
    L = [f"# Surrogate validation: {os.path.basename(os.path.normpath(a.run))}", "",
         f"Cases: {len(summary['cases'])} {summary['roles']}, samples per (case, time): {summary['samples']}, "
         f"guidance: {summary['guidance']}", ""]
    if summary["roles"].get("train"):
        L += ["Warning: some tested cases were used in training; their results do not measure generalization.", ""]
    L += ["## Criteria (computed by code)", "", "| criterion | value | threshold | passed |", "|---|---|---|---|"]
    for n, c in summary["criteria"].items():
        v = "n/a" if c["value"] is None else f"{c['value']:.3f}"
        L.append(f"| {n} | {v} | {c['threshold']} | {'not evaluated' if c['passed'] is None else c['passed']} |")
    L += ["", f"Trusted time range: the first {summary['trusted_time_fraction']:.0%} of each case's duration "
              f"(median front error <= {a.time_tol}).",
          f"Image metrics (means): {json.dumps({k: round(v, 4) for k, v in summary['image_metrics'].items()})}",
          f"Seed floor: {summary['seed_floor'].get('groups', 0)} replicate groups. {summary['seed_floor'].get('note', '')}",
          "", "![summary](summary.png)", ""]
    ce = summary.get("class_errors")
    if ce:
        L += ["## Where the class is wrong", "",
              f"{ce['errors']} of {ce['total']} cases have the wrong class at their last time"
              + (f"; {ce['adjacent_share']:.0%} of the errors are between adjacent classes" if ce["adjacent_share"] is not None else "")
              + ". Errors between adjacent classes near the stability threshold may be within the scatter of the "
                "simulation itself; MOOSE replicates with other seeds tell how much.", "",
              "![class errors](class_errors.png)", "",
              "| kind of error | cases |", "|---|---|"] + \
             [f"| {k} | {v} |" for k, v in sorted(ce["error_types"].items(), key=lambda kv: -kv[1])] + \
             ["", f"| {ce['params'][0]} range | cases | wrong |", "|---|---|---|"] + \
             [f"| {b['range'][0]:.3g} to {b['range'][1]:.3g} | {b['cases']} | {b['errors']} |" for b in ce["by_bin"]] + [""]
    if reading:
        L += ["## Qwen reading checks", "",
              f"- agreement of Qwen's answers with the metrics: {reading['metric_agreement_overall']}",
              f"- by question: {json.dumps(reading['metric_agreement'])}",
              f"- blind test accuracy (0.5 = cannot tell): {reading['blind_accuracy']} over {reading['blind_cases']} cases", ""]
    if verdict:
        L += [f"## Qwen verdict (draft, {a.qwen_model})", "",
              f"Overall: **{verdict.overall}** (consistent with the criteria: {review['overall_consistent']}; "
              f"expected {review['expected_overall']})", ""]
        if review["unknown_evidence_keys"]:
            L += [f"Unknown evidence keys (claims not supported): {', '.join(review['unknown_evidence_keys'])}", ""]
        L += [verdict.summary, "", "Findings:"] + [f"- {f.claim} [{', '.join(f.evidence)}]" for f in verdict.findings]
        L += ["", "Failure modes:"] + [f"- {x}" for x in verdict.failure_modes]
        L += ["", "Recommendations:"] + [f"- {x}" for x in verdict.recommendations]
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------- main

def load_saved(out_dir):
    with open(os.path.join(out_dir, "summary.json")) as f:
        summary = json.load(f)
    results = []
    for name in summary["cases"]:
        with open(os.path.join(out_dir, "cases", f"{name}.json")) as f:
            results.append(json.load(f))
    return results, summary


def main(argv=None):
    a = parse_args(argv)
    out_dir = a.output or os.path.join(a.run, "validation")
    case_out = os.path.join(out_dir, "cases")
    os.makedirs(case_out, exist_ok=True)

    if a.qwen_only or a.report_only:
        results, summary = load_saved(out_dir)
    else:
        kw = {"template": a.template} if a.template else {}
        sur = Surrogate(a.run, a.model, a.data, **kw)
        # Check --sweep before any generation, so a wrong name does not cost a full run.
        wrong = [p for p in a.sweep if p not in sur.independent]
        if wrong:
            raise ValueError(f"--sweep {wrong}: choose independent parameters {sur.independent}; "
                             f"{sur.derived} are derived from them by the case generator")
        names = a.cases or list(sur.split.get("val", {}))
        if not names:
            raise ValueError("the run has no validation cases; pass --cases")
        if len(sur.split.get("train", {})) == 1 and set(sur.split["train"]) == set(names):
            print("[WARN] single-case run: validation frames are interpolated times of the training case")
        dirs = discover_cases(sur.data, names, sur.variables)
        bad = sur.check_derived({n: sur.case_params(d) for n, d in dirs.items()})
        if bad:
            msg = (f"derived parameters differ from surrogate.derive() in {len(bad)} cases, e.g. "
                   f"{next(iter(bad.items()))}; the generator used for the data differs from this repository's")
            if a.sweep:
                raise ValueError(msg + "; --sweep would feed inconsistent parameters, run without it")
            print(f"[WARN] {msg} (the per-case validation uses each case's own params.json and is not affected)")
        results = [r for n, d in dirs.items() if (r := evaluate_case(n, d, sur, a, case_out)) is not None]
        if not results:
            raise ValueError("no case could be evaluated")
        floor = seed_floor(sur, a)
        sweeps = [sweep(p, results, sur, a, out_dir) for p in a.sweep]
        summary = summarize(results, floor, sweeps, a)
        summary["time_tol"] = a.time_tol
        save_json(summary, os.path.join(out_dir, "summary.json"))
        plot_summary(summary, os.path.join(out_dir, "summary.png"))
        for n, c in summary["criteria"].items():
            v = "n/a" if c["value"] is None else f"{c['value']:.3f}"
            print(f"  {n:24s} {v:>8s}  {c['threshold']:28s} "
                  f"{'not evaluated' if c['passed'] is None else ('PASS' if c['passed'] else 'FAIL')}")
        print(f"  trusted time range: first {summary['trusted_time_fraction']:.0%} of each case")
        results = [tolist(r) for r in results]
        del sur
        torch.cuda.empty_cache()  # free the GPU for Ollama

    summary["class_errors"] = class_errors(results, a)
    save_json(summary, os.path.join(out_dir, "summary.json"))
    plot_class_errors(summary["class_errors"], os.path.join(out_dir, "class_errors.png"))
    ce = summary["class_errors"]
    print(f"  class errors: {ce['errors']}/{ce['total']} ({ce['error_types']})")

    if a.report_only:  # keep the Qwen results of an earlier run in the report
        reading = verdict = review = None
        rc, vp = os.path.join(out_dir, "qwen", "reading_checks.json"), os.path.join(out_dir, "qwen", "verdict.json")
        if os.path.exists(rc):
            reading = json.load(open(rc))["reading"]
        if os.path.exists(vp):
            d = json.load(open(vp))
            verdict, review = Verdict.model_validate(d["verdict"]), d["review"]
        write_report(summary, reading, verdict, review, a, out_dir)
    elif a.no_qwen or run_qwen(results, summary, a, out_dir) is None:
        write_report(summary, None, None, None, a, out_dir)
    print(f"results in {out_dir}")


if __name__ == "__main__":
    main()
