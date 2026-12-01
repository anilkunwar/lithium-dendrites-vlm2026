"""Shared helpers for validate_surrogate.py and explore_agent.py.

- Surrogate: loads a param_diffusion run and generates images for (parameters, times).
- eta is decoded from the generated jet images (relative to each image's own color scale, like
  step0's JPGs) and measured with step1's front metrics and morphology classes.
- The case generator (phase-field-model/generate_moose_simulation_files.py) derives some
  parameters from the sampled ones (kappa, W, interface width from sigma and width_elements; L1o
  from POT_LEFT and W). The model is conditioned on all params.json keys, so a parameter that is
  changed by hand must carry its derived parameters with it; derive() repeats the generator's
  formulas and check_derived() compares them with the training cases. The element size DX is
  taken from the data (interface_width_um / width_elements of every case), because the mesh of the
  runs that produced the data may differ from the template in this repository.

Every time is generated independently: images of one sample at successive times are not one
trajectory, so statements about evolution are statistics over samples, not tracked fingers.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import torch
from diffusers import DDIMScheduler

from data import CondNormalizer, decode, frame_times, image_path, read_image
from metrics import jet_to_value
from model import ParamDiffusion, sample

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))  # step1_classify_morphology.py is in vision-language-model/
import step1_classify_morphology as step1  # noqa: E402

# step1's default class thresholds, so the classes match data/summary/morphology.
STEP1_CLASS = SimpleNamespace(uniform_amp=0.03, uniform_len=1.10, dendrite_amp=0.10, dendrite_len=1.50)
CLASSES = ("uniform", "transitional", "dendritic", "none")  # none: no deposit attached to the left edge
METRICS = ("front_mean", "front_max", "amplitude", "roughness", "length_ratio", "detached_area")
SEED_KEYS = ("seed", "SEED")

# Same constants and formulas as phase-field-model/generate_moose_simulation_files.py.
DEFAULT_TEMPLATE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "phase-field-model", "template.i")
DX = 1.0e-6           # m, element size of this repository's template; used only if the data does not give it
BV_TO_AC_RATIO = 0.3  # r = BV rate / Allen-Cahn rate, fixed by the generator
DH_MAX = 1.875        # max of h'(eta)
DERIVED = ("interface_width_um", "kappa", "W", "L1o")


def read_constants(path):
    """name -> value of the numeric GenericConstantMaterial entries of the template."""
    with open(path) as f:
        text = f.read()
    consts = {}
    for names, vals in re.findall(r"prop_names\s*=\s*'([^']*)'\s*\n(?:\s*#.*\n)*\s*prop_values\s*=\s*'([^']*)'", text):
        for n, v in zip(names.split(), vals.split()):
            try:
                consts[n] = float(v)
            except ValueError:
                pass  # placeholder such as $L1o
    return consts


def derive(values, consts, dx=DX):
    """Recompute the generator's derived parameters that are present in values (dx: element size in m)."""
    out = dict(values)
    if "width_elements" in out and "sigma" in out:
        delta = out["width_elements"] * dx
        if "interface_width_um" in out:
            out["interface_width_um"] = delta * 1e6
        if "kappa" in out:
            out["kappa"] = 3.0 * out["sigma"] * delta / 2.2
        if "W" in out:
            out["W"] = 13.2 * out["sigma"] / delta
    if "L1o" in out and "POT_LEFT" in out and "W" in out and consts:
        bv = consts["L2o"] * math.exp(consts["alpha"] * consts["Faraday"] * abs(out["POT_LEFT"]) / consts["RT"])
        out["L1o"] = bv * DH_MAX / (BV_TO_AC_RATIO * out["W"])
    return out


def morphology(eta, threshold=0.5):
    """step1 metrics and class of one (H, W) eta image (electrode on the left, column 0)."""
    m = step1.front_metrics(np.asarray(eta, dtype=np.float32), threshold)
    if m is None:
        return {**{k: 0.0 for k in METRICS}, "class": "none"}
    return {**{k: float(m[k]) for k in METRICS}, "class": step1.classify(m, STEP1_CLASS)}


def onset(classes, times):
    return next((float(t) for c, t in zip(classes, times) if c in ("transitional", "dendritic")), None)


def tolist(x):
    if isinstance(x, dict):
        return {k: tolist(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tolist(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, torch.Tensor):
        return x.tolist()
    return x


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(tolist(obj), f, indent=2)


class Surrogate:
    def __init__(self, run, model="best_model", data=None, template=DEFAULT_TEMPLATE, device=None):
        self.run = run
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model_dir = model if os.path.isdir(model) else os.path.join(run, model)
        self.model = ParamDiffusion.from_pretrained(model_dir).to(self.device).eval()
        self.ddim = DDIMScheduler.from_pretrained(os.path.join(run, "scheduler"))
        with open(os.path.join(run, "normalizers.json")) as f:
            d = json.load(f)
        self.variables, self.cond = d["variables"], CondNormalizer.from_dict(d["cond"])
        self.eta_channel = bool(d.get("eta_channel", False))  # eta learned as the last channel
        if "eta" not in self.variables:
            raise ValueError(f"the run learns {self.variables}; the morphology needs eta")
        self.eta_k = self.variables.index("eta")
        with open(os.path.join(run, "split.json")) as f:
            self.split = json.load(f)  # {"train": {case: [times]}, "val": {...}}
        cfg_path = os.path.join(run, "config.json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        self.data = data or cfg.get("data", "../data")
        self.size = self.model.config.sample_size
        self.consts = read_constants(template) if template and os.path.exists(template) else None
        self.derived = [k for k in DERIVED if k in self.cond.names]
        if self.derived and self.consts is None and "L1o" in self.derived:
            print(f"[WARN] template {template} not found: L1o cannot be recomputed when POT_LEFT changes")
        self.independent = [n for n in self.cond.names if n not in self.derived and n not in SEED_KEYS]
        self.dx, self.dx_source = self.infer_dx()

    def infer_dx(self, rtol=1e-6):
        """Element size from the data: interface_width_um * 1e-6 / width_elements, the same in every case."""
        vals = []
        for path in glob.glob(os.path.join(self.data, "*", "params.json")):
            with open(path) as f:
                p = json.load(f)
            if p.get("width_elements") and "interface_width_um" in p:
                vals.append(p["interface_width_um"] * 1e-6 / p["width_elements"])
        if not vals:
            if "interface_width_um" in self.derived or "kappa" in self.derived or "W" in self.derived:
                print(f"[WARN] no params.json with interface_width_um and width_elements under {self.data}; "
                      f"using DX = {DX:g} m of this repository's generator")
            return DX, "default"
        dx = float(np.median(vals))
        spread = max(abs(v - dx) for v in vals) / dx
        if spread > rtol:
            raise ValueError(f"the cases under {self.data} use different element sizes "
                             f"({min(vals):.4g} to {max(vals):.4g} m); derived parameters cannot be recomputed")
        print(f"element size from {len(vals)} cases: DX = {dx:.4g} m")
        return dx, f"data ({len(vals)} cases)"

    # ------------------------------------------------------------ parameters

    def complete(self, base, changes):
        """Base parameters with changes applied and the derived parameters recomputed."""
        bad = [k for k in changes if k not in self.independent]
        if bad:
            raise ValueError(f"{bad} cannot be set directly; independent parameters: {self.independent}"
                             + (f" (derived: {self.derived})" if self.derived else ""))
        return derive({**base, **changes}, self.consts, self.dx)

    def check_derived(self, params_by_case, rtol=1e-4):
        """Cases whose stored derived parameters differ from derive(); empty if the formulas match."""
        bad = {}
        for name, p in params_by_case.items():
            q = derive(p, self.consts, self.dx)
            diff = {k: (p[k], q[k]) for k in self.derived
                    if k in p and not math.isclose(p[k], q[k], rel_tol=rtol, abs_tol=1e-30)}
            if diff:
                bad[name] = diff
        return bad

    def case_params(self, case_dir):
        with open(os.path.join(case_dir, "params.json")) as f:
            return json.load(f)

    # ------------------------------------------------------------ generation

    @torch.no_grad()
    def generate(self, params, times, samples, steps=50, guidance=1.0, seed=0, batch_size=32):
        """(samples, len(times), 3V, H, W) images in [0, 1].

        The same seed gives the same starting noise for the same (sample, time) slot, so points
        with different parameters are compared with common random numbers.
        """
        conds = [(t, k) for k in range(samples) for t in times]
        p = self.cond.params(params)
        g = torch.Generator(device=self.device).manual_seed(seed)
        out = []
        for s in range(0, len(conds), batch_size):
            chunk = conds[s:s + batch_size]
            x = sample(self.model, self.ddim, p.expand(len(chunk), -1), self.cond.time([t for t, _ in chunk]),
                       steps, guidance, generator=g)
            out.append(decode(x.float().cpu()))
        imgs = torch.cat(out)
        return imgs.view(samples, len(times), *imgs.shape[1:])

    def eta_rgb(self, images):
        """(..., 3V, H, W) -> (..., 3, H, W) the eta image."""
        return images[..., 3 * self.eta_k:3 * self.eta_k + 3, :, :]

    def eta(self, images):
        """(..., C, H, W) images -> (..., H, W) eta: the learned eta channel when the images have it
        (generated by a run with --eta-channel), else decoded from the jet colors (e.g. simulated JPGs)."""
        if self.eta_channel and images.shape[-3] == 3 * len(self.variables) + 1:
            return images[..., -1, :, :].clamp(0, 1).numpy()
        rgb = self.eta_rgb(images)
        lead = rgb.shape[:-3]
        return jet_to_value(rgb.reshape(-1, *rgb.shape[-3:])).reshape(*lead, *rgb.shape[-2:]).numpy()

    def reference_eta(self, case_dir, t, tol=1e-6):
        """Decoded eta of the case's JPG closest to time t, or None if the case has no frame there."""
        t_strs, times = frame_times(case_dir, ["eta"])
        if not len(times):
            return None
        j = int(np.argmin(np.abs(times - t)))
        if abs(times[j] - t) > tol * max(1.0, abs(t)):
            return None
        img = read_image(image_path(case_dir, "eta", t_strs[j]), self.size)
        return jet_to_value(img[None]).numpy()[0]

    def end_times(self):
        """Last training/validation time of every case in the run's split."""
        out = {}
        for part in ("train", "val"):
            for case, ts in self.split.get(part, {}).items():
                if ts:
                    out[case] = max(ts)
        return out
