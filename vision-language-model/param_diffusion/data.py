"""(parameters, time) -> image samples from step0 output.

Each case has data/<case>/image_files/<var>/<var>_t<time>.jpg (jet colormap, RGB) for each
variable, and data/<case>/params.json with the sampled simulation parameters.
Every time with an image for all requested variables is one training sample:
condition = (case parameters, time), target = the variables' RGB images stacked on channels.

step0 draws each JPG with its own color scale (tripcolor without vmin/vmax), so colors are
relative to each frame; the model learns the images, not absolute field values.

With eta_channel, eta decoded from its jet colors is appended as one more channel (in [0, 1]); the
interface-weighted and morphology losses of train.py act on it.
"""

from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

VARIABLES = ("eta", "c", "pot")


def image_path(case_dir, var, t_str):
    return os.path.join(case_dir, "image_files", var, f"{var}_t{t_str}.jpg")


def frame_times(case_dir, variables=VARIABLES):
    """Sorted (time strings, times) that have a JPG for every variable."""
    common = None
    for var in variables:
        names = glob.glob(os.path.join(case_dir, "image_files", var, f"{var}_t*.jpg"))
        ts = {m.group(1) for m in (re.fullmatch(rf"{re.escape(var)}_t([-+0-9.eE]+)\.jpg", os.path.basename(n))
                                   for n in names) if m}
        common = ts if common is None else common & ts
    t_strs = sorted(common or [], key=float)
    return t_strs, np.array([float(t) for t in t_strs])


def discover_cases(data_root, names=None, variables=VARIABLES):
    """{case name: case dir} for every data/<case> with image_files/<var>/*.jpg and params.json."""
    cases = {}
    for d in sorted(glob.glob(os.path.join(data_root, "*", "image_files"))):
        case_dir = os.path.dirname(d)
        if os.path.isfile(os.path.join(case_dir, "params.json")) and len(frame_times(case_dir, variables)[0]):
            cases[os.path.basename(case_dir)] = case_dir
    if names:
        missing = [n for n in names if n not in cases]
        if missing:
            raise FileNotFoundError(f"cases with image_files/{{{','.join(variables)}}} and params.json "
                                    f"not found under {data_root}: {missing}")
        cases = {n: cases[n] for n in names}
    if not cases:
        raise FileNotFoundError(f"no data/<case>/image_files/<var>/*.jpg with params.json under {data_root}")
    return cases


def read_image(path, size=None):
    """JPG -> (3, size, size) float32 RGB in [0, 1]; row 0 is the top of the image."""
    im = Image.open(path).convert("RGB")
    if size and im.size != (size, size):
        im = im.resize((size, size), Image.BICUBIC, reducing_gap=3.0)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)


def load_case(case_dir, size=None, variables=VARIABLES, eta_channel=False):
    """Images (T, 3 * len(variables) [+ 1 eta channel], size, size) in [0, 1], times (T,), raw params dict."""
    t_strs, times = frame_times(case_dir, variables)
    frames = torch.stack([torch.cat([read_image(image_path(case_dir, v, t), size) for v in variables])
                          for t in t_strs])
    if eta_channel:
        if "eta" not in variables:
            raise ValueError("the eta channel needs eta among the variables")
        from metrics import jet_to_value_fast
        k = list(variables).index("eta")
        frames = torch.cat([frames, jet_to_value_fast(frames[:, 3 * k:3 * k + 3])[:, None]], dim=1)
    with open(os.path.join(case_dir, "params.json")) as f:
        params = json.load(f)
    return frames, times, params


def encode(x):
    """[0, 1] images -> [-1, 1] model space."""
    return 2 * x - 1


def decode(x):
    return ((x + 1) / 2).clamp(0, 1)


class CondNormalizer:
    """Parameters -> z-scores (log10 first for `log` names); time -> log1p(t) / log1p(t_max) in [0, 1].

    Parameters constant over the training cases (e.g. a single case) get std 1, i.e. z = 0,
    so the model cannot learn their effect; it only learns the time dependence.
    """

    def __init__(self, names, mean, std, log, t_max):
        self.names, self.log = list(names), list(log)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.t_max = float(t_max)

    def _raw(self, params):
        missing = [n for n in self.names if n not in params]
        if missing:
            raise KeyError(f"parameters missing: {missing}")
        v = np.array([params[n] for n in self.names], dtype=np.float64)
        for i, n in enumerate(self.names):
            if n in self.log:
                if v[i] <= 0:
                    raise ValueError(f"log-scaled parameter {n} must be positive, got {v[i]}")
                v[i] = np.log10(v[i])
        return v

    @classmethod
    def fit(cls, param_dicts, times, log=()):
        names = list(param_dicts[0])
        log = [n for n in log if n in names]
        tmp = cls(names, np.zeros(len(names)), np.ones(len(names)), log, 1.0)
        raw = np.stack([tmp._raw(p) for p in param_dicts])
        std = raw.std(axis=0)
        std[std < 1e-12 * np.maximum(np.abs(raw.mean(axis=0)), 1.0)] = 1.0
        return cls(names, raw.mean(axis=0), std, log, float(np.max(times)))

    def params(self, params):
        return torch.tensor((self._raw(params) - self.mean) / self.std, dtype=torch.float32)

    def time(self, t):
        t = np.asarray(t, dtype=np.float64)
        if (t < 0).any():
            raise ValueError("times must be >= 0")
        return torch.tensor(np.log1p(t) / np.log1p(self.t_max), dtype=torch.float32)

    def to_dict(self):
        return {"names": self.names, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "log": self.log, "t_max": self.t_max}

    @classmethod
    def from_dict(cls, d):
        return cls(d["names"], d["mean"], d["std"], d["log"], d["t_max"])


class FieldDataset(Dataset):
    """Samples in model space: (images (3V,H,W) in [-1,1], params z (P,), time s ()), plus raw time and case."""

    def __init__(self, items, cond_norm, flip=False):
        # items: list of (case, frames (T,3V,H,W) in [0,1], times (T,), params dict, frame indices)
        self.flip = flip
        self.fields, self.params, self.times, self.raw_times, self.cases = [], [], [], [], []
        for case, frames, times, params, idx in items:
            p = cond_norm.params(params)
            for i in idx:
                self.fields.append(encode(frames[i]))
                self.params.append(p)
                self.times.append(cond_norm.time(times[i]))
                self.raw_times.append(float(times[i]))
                self.cases.append(case)

    def __len__(self):
        return len(self.fields)

    def __getitem__(self, i):
        x = self.fields[i]
        # Optional y-flip (image rows): valid only if the top and bottom boundary conditions
        # are the same, since the electrode is the left boundary.
        if self.flip and torch.rand(()) < 0.5:
            x = x.flip(-2)
        return {"field": x, "params": self.params[i], "time": self.times[i]}


ROLES = ("train", "val", "test")


def split(cases, val_cases=None, test_cases=None, val_frac=0.1, test_frac=0.1, frame_every=5, seed=0):
    """Return {role: {case: frame selection}} for the roles train, val, and test.

    A selection is 'all' or ('frames', every, role).
    With >= 2 cases: whole cases are held out. --test-cases / --val-cases, otherwise a random
      test_frac / val_frac of the cases (at least one each when the fraction is > 0).
    With 1 case: frames are held out instead. Frame i with i % every == 0 is val and
      i % every == every // 2 is test, so only interpolation in time is tested.
    val selects best_model; test is never used during training.
    """
    names = list(cases)
    if len(names) == 1:
        if frame_every < 3:
            raise ValueError("--frame-every must be >= 3 to hold out val and test frames")
        return {r: {names[0]: ("frames", frame_every, r)} for r in ROLES}
    for given in (val_cases, test_cases):
        unknown = [n for n in given or [] if n not in cases]
        if unknown:
            raise ValueError(f"unknown cases {unknown}")
    if set(val_cases or []) & set(test_cases or []):
        raise ValueError(f"cases in both val and test: {sorted(set(val_cases) & set(test_cases))}")
    rng = np.random.default_rng(seed)
    pool = [n for n in rng.permutation(names).tolist() if n not in (val_cases or []) and n not in (test_cases or [])]

    def take(given, frac):
        if given is not None:
            return list(given)
        k = max(1, int(round(frac * len(names)))) if frac > 0 else 0
        out = pool[:k]
        del pool[:k]
        return out

    test = take(test_cases, test_frac)
    val = take(val_cases, val_frac)
    if not pool:
        raise ValueError(f"{len(names)} cases leave none for training with {len(val)} val and {len(test)} test; "
                         "lower --val-frac / --test-frac or set --val-cases / --test-cases")
    if not val:
        raise ValueError("the validation set is empty; it selects best_model")
    return {"train": {n: "all" for n in names if n in pool},
            "val": {n: "all" for n in sorted(val)},
            "test": {n: "all" for n in sorted(test)}}


def select(sel, n_frames):
    """Frame indices of a selection. The first and last frames are always training frames,
    so held-out times stay inside the training time range."""
    if sel == "all":
        return list(range(n_frames))
    _, every, role = sel
    rule = {"val": lambda i: i % every == 0, "test": lambda i: i % every == every // 2}
    held = {r: [i for i in range(1, n_frames - 1) if f(i)] for r, f in rule.items()}
    if role in held:
        return held[role]
    out = set(held["val"]) | set(held["test"])
    return [i for i in range(n_frames) if i not in out]
