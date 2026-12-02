"""Phase-field fields of one case on the uniform grid written by step0, plus rendering for Qwen.

step0 writes data/<case>/npy_files/<time>.npy with shape (H, W, n): rows follow y (row 0 = ymin), columns follow x
(column 0 = xmin = the electrode, where the deposit starts), channels in the order of its `variables` (default eta,
c, pot). Values are absolute: eta in [0, 1], c normalized by c_0, pot in V. Model units: length um, time ms.

With source="jpg" (or "auto" when there is no npy_files/), the frames are the step0 JPGs instead
(image_files/<var>/<var>_t<time>.jpg, jet colors, whole domain without margins): eta is decoded from the colors as
step1 does, which is close to absolute because eta spans 0..1 in every frame. step0 colors each JPG on its own
range, so the decoded c and pot are only relative (0..1 between the frame's min and max): orderings, percentiles
and ratios of gradients are meaningful, absolute values are not (Case.absolute is False).

Images for Qwen are drawn from these arrays with a fixed color range, without axes or margins, so an image point
(x, y in 0..1000, origin top-left) maps exactly onto the grid (to_grid / to_image).
"""

from __future__ import annotations

import glob
import io
import json
import os
import re
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm  # noqa: E402
import numpy as np
from PIL import Image
from scipy import ndimage, signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))  # step1_classify_morphology.py is in vision-language-model/
import step1_classify_morphology as step1  # noqa: E402

DEFAULT_TEMPLATE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "phase-field-model", "template.i")
VARIABLES = ("eta", "c", "pot")
COORD = 1000.0  # image coordinates run from 0 to COORD in x and y
# step1's default class thresholds, so the classes match data/summary/morphology.
STEP1_CLASS = SimpleNamespace(uniform_amp=0.03, uniform_len=1.10, dendrite_amp=0.10, dendrite_len=1.50)


def read_template(path):
    """Numeric GenericConstantMaterial entries (as param_diffusion/surrogate.read_constants) and the mesh size."""
    consts, domain = {}, None
    if not path or not os.path.exists(path):
        return consts, domain
    with open(path) as f:
        text = f.read()
    for names, vals in re.findall(r"prop_names\s*=\s*'([^']*)'\s*\n(?:\s*#.*\n)*\s*prop_values\s*=\s*'([^']*)'", text):
        for n, v in zip(names.split(), vals.split()):
            try:
                consts[n] = float(v)
            except ValueError:
                pass  # placeholder such as $L1o
    ext = {k: float(v) for k, v in re.findall(r"^\s*(xmin|xmax|ymin|ymax)\s*=\s*([-+0-9.eE]+)", text, re.M)}
    if {"xmax", "ymax"} <= ext.keys():
        domain = (ext["xmax"] - ext.get("xmin", 0.0), ext["ymax"] - ext.get("ymin", 0.0))
    return consts, domain


_LUT = None


def jpg_files(case_dir, var):
    """[(time, path)] of image_files/<var>/<var>_t<time>.jpg|png, sorted by time."""
    out = []
    for f in glob.glob(os.path.join(case_dir, "image_files", var, f"{var}_t*")):
        m = re.search(rf"{var}_t([-+0-9.eE]+)\.(?:jpg|png)$", os.path.basename(f))
        if m:
            out.append((float(m.group(1)), f))
    return sorted(out)


def decode_jpg(path, size):
    """jet JPG -> values in [0, 1] on a (size, size) grid, row 0 = ymin."""
    global _LUT
    if _LUT is None:
        _LUT = step1.jet_lookup()
    return step1.decode(path, _LUT, size)[0][::-1].astype(np.float64)


class Case:
    """Frames of one case. Frame i is the i-th time (npy_files/ or the eta JPGs) in increasing order."""

    def __init__(self, case_dir, template=DEFAULT_TEMPLATE, domain_um=None, variables=VARIABLES, threshold=0.5,
                 source="auto", jpg_size=256):
        self.dir = os.path.abspath(case_dir)
        self.name = os.path.basename(self.dir.rstrip("/"))
        has_npy = bool(glob.glob(os.path.join(self.dir, "npy_files", "*.npy")))
        self.source = ("npy" if has_npy else "jpg") if source == "auto" else source
        self.absolute = self.source == "npy"
        if self.source == "npy":
            timed = []
            for f in glob.glob(os.path.join(self.dir, "npy_files", "*.npy")):
                try:
                    timed.append((float(os.path.basename(f)[:-4]), f))
                except ValueError:
                    pass
            if not timed:
                raise FileNotFoundError(f"no <time>.npy files in {self.dir}/npy_files (run step0_make_dataset_from_exodus.py)")
            timed.sort()
            self.variables = tuple(variables)
            missing = {"eta", "c", "pot"} - set(self.variables)
            if missing:
                raise ValueError(f"variables must include {sorted(missing)}")
            H, W, _ = np.load(timed[0][1], mmap_mode="r").shape
        else:
            timed = step1.frame_files(self.dir)
            if not timed:
                raise FileNotFoundError(f"no eta JPGs in {self.dir}/image_files/eta (run step0)")
            # c and pot JPGs of the same time, where present
            self.jpg = {v: {round(t, 6): f for t, f in jpg_files(self.dir, v)} for v in ("c", "pot")}
            self.variables = ("eta",) + tuple(v for v in ("c", "pot") if self.jpg[v])
            H = W = int(jpg_size)
        self.times = np.array([t for t, _ in timed])
        self.files = [f for _, f in timed]
        p = os.path.join(self.dir, "params.json")
        self.params = json.load(open(p)) if os.path.exists(p) else {}
        consts, dom = read_template(template)
        # Sampled values override the template defaults (older cases sampled e.g. L2o).
        self.consts = {**consts, **{k: float(v) for k, v in self.params.items() if isinstance(v, (int, float))}}
        self.domain_um = tuple(domain_um) if domain_um else (dom or (200.0, 200.0))
        self.threshold = threshold
        self.shape = (H, W)
        self.dx = self.domain_um[0] / (W - 1)  # um per column
        self.dy = self.domain_um[1] / (H - 1)  # um per row
        self._cache = {}

    def __len__(self):
        return len(self.times)

    def check_frame(self, i):
        i = int(i)
        if not 0 <= i < len(self):
            raise ValueError(f"frame must be in 0..{len(self) - 1}")
        return i

    def frame(self, i):
        i = self.check_frame(i)
        if i not in self._cache:
            if len(self._cache) > 24:
                self._cache.pop(next(iter(self._cache)))
            if self.source == "npy":
                a = np.load(self.files[i])
                self._cache[i] = {v: np.nan_to_num(a[..., k].astype(np.float64)) for k, v in enumerate(self.variables)}
            else:
                # JPG row 0 is the top of the domain (ymax); flip so that row 0 = ymin as in the npy files.
                d = {"eta": decode_jpg(self.files[i], self.shape[0])}
                for v in ("c", "pot"):
                    f = self.jpg[v].get(round(float(self.times[i]), 6))
                    if f:
                        d[v] = decode_jpg(f, self.shape[0])
                self._cache[i] = d
        return self._cache[i]

    def need(self, *variables):
        miss = [v for v in variables if v not in self.variables]
        if miss:
            raise ValueError(f"this case has no {miss} images")

    # ------------------------------------------------------------ coordinates
    def to_grid(self, x, y):
        """Image point (0..COORD, origin top-left) -> (row, col), floats."""
        H, W = self.shape
        return (1.0 - y / COORD) * (H - 1), x / COORD * (W - 1)

    def to_image(self, row, col):
        H, W = self.shape
        return col / (W - 1) * COORD, (1.0 - row / (H - 1)) * COORD

    def um(self, row, col):
        """(row, col) -> (x_um, y_um)"""
        return col * self.dx, row * self.dy

    def rc(self, x_um, y_um):
        return y_um / self.dy, x_um / self.dx

    def sample(self, field, rows, cols):
        return ndimage.map_coordinates(field, [np.atleast_1d(rows), np.atleast_1d(cols)], order=1, mode="nearest")

    # ------------------------------------------------------------ deposit geometry
    def deposit(self, i):
        """(mask eta >= threshold, part attached to the electrode)"""
        mask = self.frame(i)["eta"] >= self.threshold
        labels, _ = ndimage.label(mask)
        left = np.setdiff1d(np.unique(labels[:, 0]), [0])
        return mask, np.isin(labels, left)

    def front(self, i):
        """Front position x_um of the attached deposit per row (0 where a row has none), sub-pixel along x."""
        eta = self.frame(i)["eta"]
        _, att = self.deposit(i)
        H, W = self.shape
        has = att.any(axis=1)
        col = np.where(has, W - 1 - np.argmax(att[:, ::-1], axis=1), 0).astype(float)
        # Interpolate the threshold crossing between the last deposit column and the next one.
        r = np.arange(H)
        c0 = col.astype(int)
        c1 = np.minimum(c0 + 1, W - 1)
        e0, e1 = eta[r, c0], eta[r, c1]
        frac = np.clip((e0 - self.threshold) / np.maximum(e0 - e1, 1e-9), 0, 1)
        return np.where(has, (col + np.where(c1 > c0, frac, 0)) * self.dx, 0.0)

    def tips(self, i, prominence_um=3.0, min_sep_um=4.0, fit_um=4.0):
        """Local maxima of the front profile, leading tip first."""
        f = self.front(i)
        pad = np.concatenate([[f.min() - 1e3], f, [f.min() - 1e3]])
        peaks, props = signal.find_peaks(pad, prominence=prominence_um, distance=max(1, int(round(min_sep_um / self.dy))))
        out = []
        for p, prom in zip(peaks - 1, props["prominences"]):
            out.append({"row": int(p), "x_um": float(f[p]), "y_um": float(p * self.dy),
                        "prominence_um": float(min(prom, f[p])), "radius_um": self.tip_radius(f, p, fit_um)})
        return sorted(out, key=lambda t: -t["x_um"])

    def tip_radius(self, f, p, fit_um):
        k = max(2, int(round(fit_um / self.dy)))
        rows = np.arange(max(0, p - k), min(len(f), p + k + 1))
        if len(rows) < 3:
            return None
        y = (rows - p) * self.dy
        a = np.polyfit(y, f[rows], 2)[0]
        return float(1.0 / (2.0 * -a)) if a < -1e-9 else None  # None: flat or concave there

    def valleys(self, i, prominence_um=1.0):
        f = self.front(i)
        pad = np.concatenate([[f.max() + 1e3], f, [f.max() + 1e3]])
        rows, _ = signal.find_peaks(-pad, prominence=prominence_um)
        return rows - 1, f

    def normal(self, i, row, col):
        """Unit normal pointing from the deposit into the electrolyte (-grad eta), in (drow, dcol) grid steps."""
        eta = ndimage.gaussian_filter(self.frame(i)["eta"], 1.0)
        gy = self.sample(np.gradient(eta, self.dy, axis=0), row, col)[0]
        gx = self.sample(np.gradient(eta, self.dx, axis=1), row, col)[0]
        n = np.hypot(gx, gy)
        if n < 1e-12:
            return 0.0, 1.0 / self.dx  # flat: straight along +x
        return -gy / n / self.dy, -gx / n / self.dx

    def interface_distance(self, i):
        """Distance (um) of every grid point to the eta = threshold interface."""
        mask = self.frame(i)["eta"] >= self.threshold
        edge = mask ^ ndimage.binary_erosion(mask)
        if not edge.any():
            return np.full(self.shape, np.inf)
        return ndimage.distance_transform_edt(~edge, sampling=(self.dy, self.dx))

    def morphology(self, i):
        """step1 metrics and class of frame i (eta from the npy, not decoded from the JPG)."""
        m = step1.front_metrics(self.frame(i)["eta"].astype(np.float32), self.threshold)
        if m is None:
            return {"class": "none"}
        return {**m, "class": step1.classify(m, STEP1_CLASS)}

    def onset_frame(self):
        """First frame whose step1 class is not uniform (None if it never happens)."""
        for i in range(len(self)):
            if self.morphology(i).get("class") in ("transitional", "dendritic"):
                return i
        return None

    def pick_frames(self, n, last=None):
        """n frame indices spread evenly over 0..last (default: the last frame), first and last included."""
        last = len(self) - 1 if last is None else last
        return sorted(set(np.linspace(0, last, min(n, last + 1)).round().astype(int).tolist()))

    # ------------------------------------------------------------ images
    def render(self, i, var="eta", size=512, vrange=None, cmap="viridis", marks=()):
        """PNG bytes of one field, y up, no margins. marks: (x, y, text, color) in image coordinates."""
        f = self.frame(i)[var]
        lo, hi = vrange or {"eta": (0.0, 1.0), "c": (0.0, max(1.2, float(np.percentile(f, 99.5))))}.get(
            var, (float(f.min()), float(f.max()) + 1e-12))
        # matplotlib.colormaps exists from 3.5; cm.get_cmap was removed in 3.9.
        cm = matplotlib.colormaps[cmap] if hasattr(matplotlib, "colormaps") else matplotlib.cm.get_cmap(cmap)
        rgb = (cm(np.clip((f - lo) / (hi - lo), 0, 1))[::-1, :, :3] * 255).astype(np.uint8)
        im = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
        if marks:
            from PIL import ImageDraw
            d = ImageDraw.Draw(im)
            for x, y, text, color in marks:
                px, py = x / COORD * size, y / COORD * size
                d.ellipse([px - 7, py - 7, px + 7, py + 7], outline=color, width=3)
                d.text((px + 9, py - 7), text, fill=color)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    def frame_table(self, frames):
        return "\n".join(f"  frame {i}: t = {self.times[i]:.6g} ms" for i in frames)
