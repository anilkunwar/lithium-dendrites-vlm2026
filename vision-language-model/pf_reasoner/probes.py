"""Measurement tools ("probes") on the absolute npy fields. Qwen calls them as tools; code evaluates hypothesis tests
with the same functions, so every number Qwen sees or is judged by comes from here.

Every call gets an id (M1, M2, ...) and is kept in Lab.log; Qwen must cite these ids. Units: length um, time ms
(model units of the template), c normalized by c_0, pot V, field V/m, current density A/m^2.
Estimates from textbook theory (Sand time, Mullins-Sekerka wavelength) are order-of-magnitude references: they
ignore parts of the model (migration, Butler-Volmer kinetics, the noise field) and say so in their `note`.
"""

from __future__ import annotations

import math

import numpy as np

DH_MAX = 1.875  # max of h'(eta)
PROBES = {}


def probe(description, **params):
    """Register a probe. params: name -> (JSON type, description[, default])."""
    def wrap(fn):
        props = {k: {"type": v[0], "description": v[1]} for k, v in params.items()}
        required = [k for k, v in params.items() if len(v) < 3]
        PROBES[fn.__name__] = {"fn": fn, "defaults": {k: v[2] for k, v in params.items() if len(v) == 3},
                               "schema": {"type": "function", "function": {
                                   "name": fn.__name__, "description": description,
                                   "parameters": {"type": "object", "properties": props, "required": required}}}}
        return fn
    return wrap


FRAME = ("integer", "frame index (see the frame table)")
RELATIVE_NOTE = ("from JPGs: eta decoded from colors; c and pot are relative to each frame's color range (0..1), so "
                 "only orderings and ratios of their gradients are meaningful")


def r(x, n=4):
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if not math.isfinite(x) else float(f"{x:.{n}g}")
    return x


def rnd(d):
    return {k: (rnd(v) if isinstance(v, dict) else [rnd(e) if isinstance(e, dict) else r(e) for e in v]
                if isinstance(v, list) else r(v)) for k, v in d.items()}


class Lab:
    def __init__(self, case, prominence_um=3.0, ahead_um=5.0):
        self.case = case
        self.prominence_um = prominence_um
        self.ahead_um = ahead_um
        self.log = []  # {"id", "probe", "args", "result", "source"}

    @staticmethod
    def tools(exclude=()):
        return [p["schema"] for n, p in PROBES.items() if n not in exclude]

    def call(self, name, args, source="qwen"):
        if name not in PROBES:
            raise KeyError(f"unknown probe {name}; available: {sorted(PROBES)}")
        args = {**PROBES[name]["defaults"], **(args or {})}
        try:
            result = rnd(PROBES[name]["fn"](self, **args))
        except (TypeError, ValueError, KeyError, IndexError) as e:
            result = {"error": f"{type(e).__name__}: {e}"}
        if not self.case.absolute and "error" not in result:
            result["scale"] = RELATIVE_NOTE
        rec = {"id": f"M{len(self.log) + 1}", "probe": name, "args": args, "result": result, "source": source}
        self.log.append(rec)
        return rec

    def ids(self):
        return {rec["id"] for rec in self.log}

    def find(self, name, args, source=None):
        args = {**PROBES.get(name, {}).get("defaults", {}), **(args or {})}
        return [rec for rec in self.log if rec["probe"] == name and rec["args"] == args
                and (source is None or rec["source"] == source)]

    # ------------------------------------------------------------ helpers
    def tip_near(self, i, y_um):
        tips = self.case.tips(i, self.prominence_um)
        if not tips:
            return None, tips
        return min(tips, key=lambda t: abs(t["y_um"] - y_um)), tips

    def ahead(self, i, row, x_um):
        """Values a distance ahead_um in front of the interface point (row, x_um), along its normal."""
        c = self.case
        col = x_um / c.dx
        dr, dc = c.normal(i, row, col)
        rr, cc = row + dr * self.ahead_um, col + dc * self.ahead_um
        f = c.frame(i)
        gpot_x = np.gradient(f["pot"], c.dx, axis=1)
        gpot_y = np.gradient(f["pot"], c.dy, axis=0)
        E = math.hypot(c.sample(gpot_x, rr, cc)[0], c.sample(gpot_y, rr, cc)[0]) * 1e6  # V/um -> V/m
        return {"c": float(c.sample(f["c"], rr, cc)[0]), "E": E, "pot": float(c.sample(f["pot"], rr, cc)[0]),
                "eta": float(c.sample(f["eta"], rr, cc)[0])}

    def c_far(self, i):
        return float(self.case.frame(i)["c"][:, -3:].mean())


# ---------------------------------------------------------------- probes

@probe("Morphology of the attached deposit (step1 metrics, fractions of the domain) plus front and area in um.",
       frame=FRAME)
def front_metrics(lab, frame):
    c = lab.case
    m = c.morphology(frame)
    f = c.front(frame)
    _, att = c.deposit(frame)
    return {**{k: v for k, v in m.items()}, "time_ms": c.times[frame], "front_mean_um": f.mean(),
            "front_max_um": f.max(), "front_min_um": f.min(), "deposit_area_um2": att.sum() * c.dx * c.dy,
            "n_tips": len(c.tips(frame, lab.prominence_um))}


@probe("Tips (local maxima of the front profile, prominence >= the tip threshold), leading tip first: position, "
       "prominence and radius of curvature (parabola fit; null = flat).", frame=FRAME)
def tips(lab, frame):
    t = lab.case.tips(frame, lab.prominence_um)
    out = {"n_tips": len(t), "prominence_threshold_um": lab.prominence_um,
           "tips": [{k: v for k, v in x.items() if k != "row"} for x in t[:12]]}
    if t:
        out.update(lead_x_um=t[0]["x_um"], lead_y_um=t[0]["y_um"],
                   mean_spacing_um=float(np.diff(sorted(x["y_um"] for x in t)).mean()) if len(t) > 1 else None)
    return out


@probe("Environment of the tip nearest to y_um compared with the nearest front valley: c, field strength E, "
       "electrolyte current density i = S2o*E, a distance ahead_um in front of the interface along its normal. "
       "depletion = 1 - c/c_far; ratios are tip/valley.",
       frame=FRAME, y_um=("number", "y position (um) of the tip"),
       ahead_um=("number", "distance ahead of the interface (um)", 5.0))
def tip_environment(lab, frame, y_um, ahead_um=5.0):
    c = lab.case
    tip, _ = lab.tip_near(frame, y_um)
    if tip is None:
        return {"error": "no tip at this frame"}
    old, lab.ahead_um = lab.ahead_um, ahead_um
    try:
        at_tip = lab.ahead(frame, tip["row"], tip["x_um"])
        rows, f = c.valleys(frame)
        if len(rows):
            v = rows[np.argmin(np.abs(rows - tip["row"]))]
        else:
            v = int(np.argmin(f))
        at_val = lab.ahead(frame, v, f[v])
    finally:
        lab.ahead_um = old
    cf = lab.c_far(frame)
    geo = {"tip_x_um": tip["x_um"], "tip_y_um": tip["y_um"], "radius_um": tip["radius_um"],
           "valley_x_um": f[v], "valley_y_um": v * c.dy}
    if not c.absolute:  # relative c and pot: an affine rescaling keeps orderings and the E ratio
        return {**geo, "c_rel_tip": at_tip["c"], "c_rel_valley": at_val["c"], "c_rel_far": cf,
                "c_rel_tip_minus_valley": at_tip["c"] - at_val["c"],
                "E_ratio": at_tip["E"] / max(at_val["E"], 1e-12), "eta_sampled_tip": at_tip["eta"]}
    s2 = c.consts.get("S2o", float("nan"))
    return {"tip_x_um": tip["x_um"], "tip_y_um": tip["y_um"], "radius_um": tip["radius_um"],
            "valley_x_um": f[v], "valley_y_um": v * c.dy, "c_far": cf,
            "c_tip": at_tip["c"], "c_valley": at_val["c"],
            "depletion_tip": 1 - at_tip["c"] / cf, "depletion_valley": 1 - at_val["c"] / cf,
            "c_ratio": at_tip["c"] / max(at_val["c"], 1e-9),
            "E_tip_V_m": at_tip["E"], "E_valley_V_m": at_val["E"], "E_ratio": at_tip["E"] / max(at_val["E"], 1e-12),
            "i_tip_A_m2": s2 * at_tip["E"], "i_valley_A_m2": s2 * at_val["E"],
            "eta_sampled_tip": at_tip["eta"], "note": "eta_sampled_tip should be ~0 (point in the electrolyte)"}


@probe("Values of one variable along a horizontal line y = y_um from x_from_um to x_to_um.",
       frame=FRAME, var=("string", "eta, c or pot"), y_um=("number", "y (um)"),
       x_from_um=("number", "start x (um)"), x_to_um=("number", "end x (um)"), n=("integer", "points (<= 24)", 12))
def line_profile(lab, frame, var, y_um, x_from_um, x_to_um, n=12):
    c = lab.case
    xs = np.linspace(x_from_um, x_to_um, max(2, min(int(n), 24)))
    vals = c.sample(c.frame(frame)[var], np.full_like(xs, y_um / c.dy), xs / c.dx)
    return {"x_um": xs.tolist(), "values": vals.tolist(), "min": vals.min(), "max": vals.max(),
            "x_at_min_um": xs[np.argmin(vals)], "x_at_max_um": xs[np.argmax(vals)]}


@probe("Statistics of one variable in a box, restricted to metal (eta>0.9), electrolyte (eta<0.1), interface "
       "(0.1..0.9) or all.", frame=FRAME, var=("string", "eta, c or pot"),
       x0_um=("number", "box x min"), x1_um=("number", "box x max"), y0_um=("number", "box y min"),
       y1_um=("number", "box y max"), where=("string", "all, metal, electrolyte or interface", "all"))
def region_stats(lab, frame, var, x0_um, x1_um, y0_um, y1_um, where="all"):
    c = lab.case
    f = c.frame(frame)
    H, W = c.shape
    rr, cc = np.meshgrid(np.arange(H) * c.dy, np.arange(W) * c.dx, indexing="ij")
    sel = (cc >= x0_um) & (cc <= x1_um) & (rr >= y0_um) & (rr <= y1_um)
    eta = f["eta"]
    sel &= {"all": True, "metal": eta > 0.9, "electrolyte": eta < 0.1, "interface": (eta >= 0.1) & (eta <= 0.9)}[where]
    if not sel.any():
        return {"error": "empty selection"}
    v = f[var][sel]
    return {"mean": v.mean(), "min": v.min(), "max": v.max(), "std": v.std(), "area_um2": sel.sum() * c.dx * c.dy}


@probe("eta, c, pot and field strength at one point, and its distance to the interface.",
       frame=FRAME, x_um=("number", "x (um)"), y_um=("number", "y (um)"))
def point_value(lab, frame, x_um, y_um):
    c = lab.case
    row, col = c.rc(x_um, y_um)
    f = c.frame(frame)
    out = {v: c.sample(f[v], row, col)[0] for v in ("eta", "c", "pot")}
    gx = c.sample(np.gradient(f["pot"], c.dx, axis=1), row, col)[0]
    gy = c.sample(np.gradient(f["pot"], c.dy, axis=0), row, col)[0]
    out["E_V_m"] = math.hypot(gx, gy) * 1e6
    out["interface_distance_um"] = c.sample(c.interface_distance(frame), row, col)[0]
    return out


@probe("Follow the tip nearest to y_um from frame_from to frame_to (nearest tip at frame_to). Tip speed, mean "
       "front speed, the leading tip's speed and whether the tip fell behind.",
       frame_from=FRAME, frame_to=FRAME, y_um=("number", "y (um) of the tip at frame_from"))
def tip_track(lab, frame_from, frame_to, y_um):
    c = lab.case
    a, _ = lab.tip_near(frame_from, y_um)
    if a is None:
        return {"error": "no tip at frame_from"}
    b, tips_to = lab.tip_near(frame_to, a["y_um"])
    dt = c.times[frame_to] - c.times[frame_from]
    if dt <= 0:
        return {"error": "frame_to must be later than frame_from"}
    lead_a = c.tips(frame_from, lab.prominence_um)[0]
    out = {"dt_ms": dt, "tip_y_from_um": a["y_um"], "tip_x_from_um": a["x_um"],
           "front_mean_speed_um_ms": (c.front(frame_to).mean() - c.front(frame_from).mean()) / dt,
           "lead_speed_um_ms": (tips_to[0]["x_um"] - lead_a["x_um"]) / dt if tips_to else None}
    if b is None or abs(b["y_um"] - a["y_um"]) > 3 * lab.prominence_um + 5:
        f = c.front(frame_to)
        row = int(round(a["row"]))
        out.update(tip_found=False, speed_um_ms=(f[row] - a["x_um"]) / dt)
    else:
        out.update(tip_found=True, tip_y_to_um=b["y_um"], tip_x_to_um=b["x_um"], speed_um_ms=(b["x_um"] - a["x_um"]) / dt)
    lead = out["lead_speed_um_ms"]
    out["speed_ratio_to_lead"] = out["speed_um_ms"] / lead if lead else None
    return out


@probe("Deposit growth between two frames: area rate, mean front speed and the mean deposition current density "
       "i = F*c_s*(dA/dt)/height.", frame_from=FRAME, frame_to=FRAME)
def growth_rate(lab, frame_from, frame_to):
    c = lab.case
    dt = c.times[frame_to] - c.times[frame_from]
    if dt <= 0:
        return {"error": "frame_to must be later than frame_from"}
    area = [c.deposit(i)[1].sum() * c.dx * c.dy for i in (frame_from, frame_to)]
    dA = (area[1] - area[0]) / dt  # um^2/ms
    i_mean = c.consts["Faraday"] * c.consts["c_s"] * dA * 1e-9 / (c.domain_um[1] * 1e-6)
    return {"dt_ms": dt, "area_rate_um2_ms": dA, "front_mean_speed_um_ms": (c.front(frame_to).mean()
            - c.front(frame_from).mean()) / dt, "i_mean_A_m2": i_mean}


@probe("Power spectrum of the front profile: the three strongest wavelengths (um) and their share of the "
       "front variance (mean removed, Hann window).", frame=FRAME)
def front_spectrum(lab, frame):
    c = lab.case
    f = c.front(frame)
    f = (f - f.mean()) * np.hanning(len(f))
    p = np.abs(np.fft.rfft(f)) ** 2
    p[0] = 0
    tot = p.sum()
    if tot <= 0:
        return {"error": "flat front"}
    k = np.argsort(p)[::-1][:3]
    L = len(f) * c.dy
    return {"modes": [{"wavelength_um": L / j, "share": p[j] / tot} for j in k if j > 0],
            "dominant_wavelength_um": L / k[0] if k[0] > 0 else None, "front_std_um": c.front(frame).std()}


@probe("Sand time tau_s = pi*D*(c_0*F)^2/(4*i^2) for the mean current of growth_rate(frame_from, frame_to), with "
       "D = Dl, compared with the first non-uniform frame (step1 class).", frame_from=FRAME, frame_to=FRAME)
def sand_time(lab, frame_from, frame_to):
    c = lab.case
    g = growth_rate(lab, frame_from, frame_to)
    if "error" in g:
        return g
    k = c.consts
    i = abs(g["i_mean_A_m2"])
    tau = math.pi * k["Dl"] * (k["c_0"] * k["Faraday"]) ** 2 / (4 * i ** 2) * 1e3 if i > 0 else None  # s -> ms
    on = c.onset_frame()
    t_on = c.times[on] if on is not None else None
    return {"i_mean_A_m2": i, "tau_sand_ms": tau, "onset_frame": on, "onset_time_ms": t_on,
            "onset_over_tau": t_on / tau if (tau and t_on is not None) else None,
            "note": "single-ion estimate: migration and transference number are ignored"}


@probe("Mullins-Sekerka estimate of the fastest-growing wavelength lambda = 2*pi*sqrt(3*d0*l_D), capillary length "
       "d0 = sigma*molar_vol/RT, diffusion length l_D = Dl/v (v: mean front speed between the frames), compared "
       "with the measured dominant wavelength at frame_to and the grid spacing.", frame_from=FRAME, frame_to=FRAME)
def mullins_sekerka(lab, frame_from, frame_to):
    c = lab.case
    k = c.consts
    sigma = k.get("sigma")
    W = k.get("W", k.get("Wo"))
    kappa = k.get("kappa", k.get("ko"))
    if sigma is None and W is not None and kappa is not None:
        sigma = math.sqrt(kappa * W) / (3 * math.sqrt(2))  # tanh profile of kappa/2 |grad eta|^2 + W eta^2 (1-eta)^2
    g = growth_rate(lab, frame_from, frame_to)
    if sigma is None or "error" in g or g["front_mean_speed_um_ms"] <= 0:
        return {"error": "needs sigma (or kappa and W) in params.json and a front that advances"}
    v = g["front_mean_speed_um_ms"] * 1e-3  # um/ms -> m/s
    d0 = sigma * k["molar_vol"] / k["RT"]
    lD = k["Dl"] / v
    lam = 2 * math.pi * math.sqrt(3 * d0 * lD) * 1e6
    s = front_spectrum(lab, frame_to)
    meas = s.get("dominant_wavelength_um")
    return {"sigma_J_m2": sigma, "d0_um": d0 * 1e6, "l_D_um": lD * 1e6, "lambda_ms_um": lam,
            "lambda_measured_um": meas, "ratio_measured_over_ms": meas / lam if meas else None,
            "grid_um": c.dy, "note": "diffusion-limited theory; below the interface width or grid it cannot be resolved"}


@probe("Dimensionless ratios of the case: Butler-Volmer rate over Allen-Cahn restoring rate "
       "r = L2o*exp(alpha*F*|POT_LEFT|/RT)*1.875/(L1o*W) (keep < ~0.3), F*|POT_LEFT|/RT, and the domain length "
       "over the diffusion length Dl/v (v between the frames).", frame_from=FRAME, frame_to=FRAME)
def dimensionless(lab, frame_from, frame_to):
    c = lab.case
    k = c.consts
    out, missing = {}, []
    pot = k.get("POT_LEFT")
    if pot is not None:
        out["F_pot_over_RT"] = k["Faraday"] * abs(pot) / k["RT"]
        bv = k.get("L2o", float("nan")) * math.exp(k["alpha"] * k["Faraday"] * abs(pot) / k["RT"]) * DH_MAX
        W = k.get("W", k.get("Wo"))
        if W and k.get("L1o"):
            out["bv_over_ac"] = bv / (k["L1o"] * W)
        else:
            missing.append("W/L1o")
    else:
        missing.append("POT_LEFT")
    g = growth_rate(lab, frame_from, frame_to)
    if "error" not in g and g["front_mean_speed_um_ms"] > 0:
        lD = k["Dl"] / (g["front_mean_speed_um_ms"] * 1e-3) * 1e6
        out.update(l_D_um=lD, domain_over_l_D=c.domain_um[0] / lD)
    out["missing"] = missing
    return out


@probe("Checks for numerical artefacts: c range, c inside the metal (should be ~0 there), area with c above the "
       "pile-up threshold, diffuse interface (0.3<eta<0.7 area / deposit area), eta outside [0, 1], detached deposit.",
       frame=FRAME, c_pileup=("number", "c threshold for ion pile-up", 1.5))
def artifact_check(lab, frame, c_pileup=1.5):
    c = lab.case
    f = c.frame(frame)
    eta, cc = f["eta"], f.get("c")
    mask, att = c.deposit(frame)
    metal = eta > 0.9
    a = c.dx * c.dy
    if not c.absolute:
        out = {"diffuse_fraction": ((eta > 0.3) & (eta < 0.7)).sum() / max(mask.sum(), 1),
               "detached_area_um2": (mask & ~att).sum() * c.dx * c.dy,
               "note": "JPG data: c range and ions in the metal cannot be checked (relative colors)"}
        out["flags"] = ["diffuse_interface"] if out["diffuse_fraction"] > 0.3 else []
        return out
    out = {"c_max": cc.max(), "c_min": cc.min(), "c_mean_in_metal": cc[metal].mean() if metal.any() else None,
           "pileup_area_um2": (cc > c_pileup).sum() * a,
           "diffuse_fraction": ((eta > 0.3) & (eta < 0.7)).sum() / max(mask.sum(), 1),
           "eta_min": eta.min(), "eta_max": eta.max(), "detached_area_um2": (mask & ~att).sum() * a}
    flags = []
    if out["c_max"] > c_pileup:
        flags.append("ion_pileup")
    if out["c_min"] < -0.05:
        flags.append("negative_c")
    if out["c_mean_in_metal"] is not None and out["c_mean_in_metal"] > 0.5:
        flags.append("ions_in_metal")
    if out["diffuse_fraction"] > 0.3:
        flags.append("diffuse_interface")
    if out["eta_min"] < -0.05 or out["eta_max"] > 1.05:
        flags.append("eta_out_of_range")
    out["flags"] = flags
    return out


# ---------------------------------------------------------------- tests of hypotheses

OPS = {"<": lambda a, b: a < b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b}


def evaluate_test(lab, test):
    """Run a pre-stated test {probe, args, key, op, value | low/high | rhs{probe,args,key}, factor}; code decides.

    Returns (passed: bool | None, record) where None means the quantity could not be measured."""
    rec = {"lhs_id": None, "rhs_id": None, "lhs": None, "rhs": None, "passed": None, "reason": ""}
    try:
        a = lab.call(test["probe"], test.get("args", {}), source="test")
    except KeyError as e:
        rec["reason"] = str(e)
        return None, rec
    rec["lhs_id"] = a["id"]
    lhs = a["result"].get(test["key"])
    rec["lhs"] = lhs
    if not isinstance(lhs, (int, float)) or isinstance(lhs, bool):
        rec["reason"] = f"key {test['key']!r} is not a number in {test['probe']}: {a['result'].get('error', '')}"
        return None, rec
    op = test["op"]
    if op == "between":
        lo, hi = test.get("low"), test.get("high")
        if lo is None or hi is None:
            rec["reason"] = "between needs low and high"
            return None, rec
        rec["passed"] = bool(lo <= lhs <= hi)
        return rec["passed"], rec
    if test.get("rhs"):
        rhs_t = test["rhs"]
        try:
            b = lab.call(rhs_t["probe"], rhs_t.get("args", {}), source="test")
        except KeyError as e:
            rec["reason"] = str(e)
            return None, rec
        rec["rhs_id"] = b["id"]
        rhs = b["result"].get(rhs_t["key"])
        if not isinstance(rhs, (int, float)) or isinstance(rhs, bool):
            rec["reason"] = f"rhs key {rhs_t['key']!r} is not a number"
            return None, rec
        rhs = rhs * (test.get("factor") or 1.0)
    else:
        rhs = test.get("value")
        if rhs is None:
            rec["reason"] = "needs value, rhs or low/high"
            return None, rec
    rec["rhs"] = rhs
    if op not in OPS:
        rec["reason"] = f"unknown op {op}"
        return None, rec
    rec["passed"] = bool(OPS[op](lhs, rhs))
    return rec["passed"], rec
