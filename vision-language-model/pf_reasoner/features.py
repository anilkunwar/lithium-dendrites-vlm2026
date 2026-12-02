"""Observables of one case from its eta frames (JPG or npy), shared by laws.py and counterfactual.py.

measure(case, i)   morphology at one frame: front (um), amplitude (um), tips, dominant spacing, class
observables(case)  one row per case for the law search: onset time, front speed before onset, growth rate of the
                   front amplitude, finger spacing, final morphology
Lengths in um, times in ms (model units).
"""

from __future__ import annotations

import math

import numpy as np

CLASS_RANK = {"none": -1, "uniform": 0, "transitional": 1, "dendritic": 2}


def spacing(case, i):
    """Dominant wavelength (um) of the front profile (mean removed, Hann window); None for a flat front."""
    f = case.front(i)
    f = (f - f.mean()) * np.hanning(len(f))
    p = np.abs(np.fft.rfft(f)) ** 2
    p[0] = 0
    if p.sum() <= 0:
        return None
    return float(len(f) * case.dy / int(np.argmax(p)))


def measure(case, i, prominence_um=3.0):
    m = case.morphology(i)
    f = case.front(i)
    tips = case.tips(i, prominence_um)
    _, att = case.deposit(i)
    return {"frame": int(i), "time_ms": float(case.times[i]), "class": m.get("class", "none"),
            "front_mean_um": float(f.mean()), "front_max_um": float(f.max()),
            "amplitude_um": float(np.percentile(f, 95) - np.percentile(f, 5)),
            "length_ratio": float(m.get("length_ratio", 0.0)), "n_tips": len(tips),
            "spacing_um": spacing(case, i) if len(tips) > 1 else None,
            "lead_tip_x_um": tips[0]["x_um"] if tips else None, "lead_tip_y_um": tips[0]["y_um"] if tips else None,
            "tip_ys_um": [t["y_um"] for t in tips], "deposit_area_um2": float(att.sum() * case.dx * case.dy),
            "detached_area": float(m.get("detached_area", 0.0))}


def slope(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float)
    return float(np.polyfit(t, y, 1)[0]) if len(t) >= 2 and np.ptp(t) > 0 else None


def observables(case, every=1, prominence_um=3.0, amp_window=(1.0, 0.25)):
    """amp_window: amplitude range (um, fraction of the domain width) for the exponential growth fit."""
    idx = sorted(set(range(0, len(case), every)) | {len(case) - 1})
    series = [measure(case, i, prominence_um) for i in idx]
    on = next((s for s in series if s["class"] in ("transitional", "dendritic")), None)
    pre = [s for s in series if on is None or s["time_ms"] <= on["time_ms"]]
    lo, hi = amp_window[0], amp_window[1] * case.domain_um[0]
    grow = [s for s in series if lo <= s["amplitude_um"] <= hi]
    rate = slope([s["time_ms"] for s in grow], [math.log(s["amplitude_um"]) for s in grow]) if len(grow) >= 3 else None
    ref = next((s for s in series if s["class"] == "dendritic"), series[-1])
    last = series[-1]
    return {"onset_time": on["time_ms"] if on else None,
            "front_speed": slope([s["time_ms"] for s in pre], [s["front_mean_um"] for s in pre]),
            "amp_growth_rate": rate, "spacing": ref["spacing_um"], "spacing_frame_time": ref["time_ms"],
            "n_tips_final": last["n_tips"], "amplitude_final": last["amplitude_um"],
            "length_ratio_final": last["length_ratio"], "front_final": last["front_mean_um"],
            "class_final": last["class"], "nonuniform_final": int(last["class"] in ("transitional", "dendritic")),
            "dendritic_final": int(last["class"] == "dendritic"), "duration": last["time_ms"],
            "n_frames": len(case)}, series
