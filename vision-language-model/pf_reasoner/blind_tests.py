"""Blind tests that measure whether Qwen understands the physics, not only the pictures.

forecast       Qwen sees the eta frames up to a cut and predicts the front at the next shown frame: front position on
               8 rows, number of tips and step1 class. Scored against the simulation and two baselines: persistence
               (nothing moves) and linear extrapolation of each row from the last two frames.
               skill = 1 - MAE / MAE_persistence (> 0 beats persistence).
hidden_fields  Qwen sees only eta and points where Li+ is most depleted and where the field is strongest in the
               electrolyte near the deposit. Scored by the percentile of the true value at that point among the
               electrolyte pixels within --band-um of the interface (1 = the extreme, 0.5 = chance), next to the
               baseline "a point just ahead of the leading tip".
"""

from __future__ import annotations

from typing import List, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from qwen_client import b64, submit_tool

N_ROWS = 8


class Forecast(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reasoning: str = Field(max_length=1000)
    front_x: List[float] = Field(description=f"{N_ROWS} image x values (0..1000) of the front on the marked rows, top to bottom")
    n_tips: int = Field(ge=0)
    morphology: Literal["uniform", "transitional", "dendritic"]


class Point(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: float = Field(ge=0, le=1000)
    y: float = Field(ge=0, le=1000)


class HiddenGuess(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reasoning: str = Field(max_length=1000)
    lowest_c: Point
    strongest_field: Point


def row_marks():
    ys = [(j + 0.5) / N_ROWS * 1000 for j in range(N_ROWS)]
    return ys, [(15, y, f"r{j + 1}", "red") for j, y in enumerate(ys)]


FORECAST = """Phase-field simulation of lithium electrodeposition: eta images (yellow = metal, purple = electrolyte),
electrode on the left edge, growth to the right, domain {Lx:g} x {Ly:g} um. The images are, in time order:
{table}
The red circles at the left edge mark {n} rows r1..r{n} at image y = {ys}.

Predict the image at t = {t_next:g} ms. For each marked row give the image x (0 = left edge, 1000 = right edge) of the
right-most point of the deposit attached to the electrode on that row, the number of tips, and the morphology
(uniform: flat front; transitional: wavy; dendritic: fingers). Think about how fast each part of the front moved
and why. Call submit_forecast. Write reasoning in {lang}."""

HIDDEN = """Phase-field simulation of lithium electrodeposition at t = {t:g} ms: eta image (yellow = metal, purple =
electrolyte), electrode at the left edge held at {pot} V, electrolyte bulk at the right edge (c = 1, pot = 0),
domain {Lx:g} x {Ly:g} um. You do NOT see the Li+ concentration c or the potential.
From the shape of the deposit, give (x, y from 0 to 1000, origin top-left) the point in the electrolyte within
{band:g} um of the deposit where c is lowest, and the point where the electric field is strongest. Explain the
physics. Call submit_guess. Write reasoning in {lang}."""


def forecast(qwen, case, model, shown, fractions=(0.5, 0.75), context=4, think=True, lang="English",
             prominence_um=3.0):
    ys, marks = row_marks()
    rows = [case.to_grid(0, y)[0] for y in ys]
    results = []
    for frac in fractions:
        k = int(round(frac * (len(shown) - 1)))
        if k < 1 or k + 1 >= len(shown):
            continue
        ctx, tgt = shown[max(0, k - context + 1):k + 1], shown[k + 1]
        imgs = [case.render(i, "eta", size=512, marks=marks) for i in ctx]
        table = "\n".join(f"  image {j + 1}: t = {case.times[i]:.6g} ms" for j, i in enumerate(ctx))
        prompt = FORECAST.format(Lx=case.domain_um[0], Ly=case.domain_um[1], table=table, n=N_ROWS,
                                 ys=", ".join(f"{y:.0f}" for y in ys), t_next=case.times[tgt], lang=lang)
        msgs = [{"role": "user", "content": prompt, "images": b64(imgs)}]
        check = lambda f: [] if len(f.front_x) == N_ROWS else [f"front_x needs {N_ROWS} values"]
        ans, thoughts = qwen.session(model, msgs, [submit_tool("submit_forecast", Forecast, "Submit the forecast.")],
                                     lambda n, a: {"error": "no probes in this test"}, "submit_forecast", Forecast,
                                     think=think, max_turns=4, check=check, tag=f"forecast_{tgt}")
        rec = {"context_frames": ctx, "target_frame": tgt, "t_target": case.times[tgt]}
        if ans is None:
            results.append({**rec, "error": "no valid answer"})
            continue
        ri = np.clip(np.round(rows).astype(int), 0, case.shape[0] - 1)
        true = case.front(tgt)[ri]
        last, prev = case.front(ctx[-1])[ri], case.front(ctx[-2])[ri] if len(ctx) > 1 else case.front(ctx[-1])[ri]
        t0, t1, t2 = (case.times[ctx[-2]] if len(ctx) > 1 else case.times[ctx[-1]]), case.times[ctx[-1]], case.times[tgt]
        lin = last + (last - prev) * ((t2 - t1) / (t1 - t0) if t1 > t0 else 0.0)
        pred = np.array(ans.front_x) / 1000 * case.domain_um[0]
        mae = lambda p: float(np.mean(np.abs(p - true)))
        m = case.morphology(tgt)
        n_true = len(case.tips(tgt, prominence_um))
        results.append({**rec, "front_true_um": true.tolist(), "front_pred_um": pred.tolist(),
                        "mae_um": mae(pred), "mae_persistence_um": mae(last), "mae_linear_um": mae(lin),
                        "skill_vs_persistence": 1 - mae(pred) / mae(last) if mae(last) > 0 else None,
                        "skill_vs_linear": 1 - mae(pred) / mae(lin) if mae(lin) > 0 else None,
                        "n_tips_pred": ans.n_tips, "n_tips_true": n_true,
                        "class_pred": ans.morphology, "class_true": m.get("class"),
                        "reasoning": ans.reasoning, "thinking_chars": sum(len(t) for t in thoughts)})
    return results


def field_maps(case, i):
    f = case.frame(i)
    E = np.hypot(np.gradient(f["pot"], case.dx, axis=1), np.gradient(f["pot"], case.dy, axis=0)) * 1e6
    return f["c"], E


def percentile_scores(case, i, c, E, band, row, col):
    cv = float(case.sample(c, row, col)[0])
    ev = float(case.sample(E, row, col)[0])
    return {"c_at_point": cv, "E_at_point_V_m": ev, "c_score": float((c[band] >= cv).mean()),
            "E_score": float((E[band] <= ev).mean()),
            "eta_at_point": float(case.sample(case.frame(i)["eta"], row, col)[0])}


def hidden_fields(qwen, case, lab, model, frame, band_um=20.0, think=True, lang="English"):
    img = case.render(frame, "eta", size=512)
    prompt = HIDDEN.format(t=case.times[frame], pot=case.params.get("POT_LEFT", "a negative potential"),
                           Lx=case.domain_um[0], Ly=case.domain_um[1], band=band_um, lang=lang)
    msgs = [{"role": "user", "content": prompt, "images": b64([img])}]
    ans, thoughts = qwen.session(model, msgs, [submit_tool("submit_guess", HiddenGuess, "Submit the two points.")],
                                 lambda n, a: {"error": "no probes in this test"}, "submit_guess", HiddenGuess,
                                 think=think, max_turns=4, tag=f"hidden_{frame}")
    rec = {"frame": frame, "t": case.times[frame], "band_um": band_um}
    if ans is None:
        return {**rec, "error": "no valid answer"}
    c, E = field_maps(case, frame)
    band = (case.frame(frame)["eta"] < 0.1) & (case.interface_distance(frame) <= band_um)
    if not band.any():
        return {**rec, "error": "no electrolyte near the interface"}
    out = {**rec, "reasoning": ans.reasoning, "thinking_chars": sum(len(t) for t in thoughts)}
    for name, p in (("lowest_c", ans.lowest_c), ("strongest_field", ans.strongest_field)):
        out[name] = {"x": p.x, "y": p.y, **percentile_scores(case, frame, c, E, band, *case.to_grid(p.x, p.y))}
    tips = case.tips(frame, lab.prominence_um)
    if tips:
        t = tips[0]
        dr, dc = case.normal(frame, t["row"], t["x_um"] / case.dx)
        r, cc = t["row"] + dr * lab.ahead_um, t["x_um"] / case.dx + dc * lab.ahead_um
        out["baseline_lead_tip"] = percentile_scores(case, frame, c, E, band, r, cc)
    return out
