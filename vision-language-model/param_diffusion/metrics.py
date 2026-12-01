"""Image metrics between generated and simulated JPG images, (B, 3V, H, W) RGB in [0, 1]."""

from __future__ import annotations

import matplotlib
import torch
from matplotlib import cm

_JET = None


def jet_to_value(rgb, levels=256):
    """(B, 3, H, W) jet-colored RGB -> (B, H, W) colormap value in [0, 1] (nearest jet color)."""
    global _JET
    if _JET is None:
        try:
            cmap = matplotlib.colormaps["jet"]
        except AttributeError:  # matplotlib < 3.5
            cmap = cm.get_cmap("jet")
        _JET = torch.tensor(cmap(torch.linspace(0, 1, levels).numpy())[:, :3], dtype=torch.float32)
    jet = _JET.to(rgb.device)
    B, _, H, W = rgb.shape
    px = rgb.permute(0, 2, 3, 1).reshape(-1, 3)
    idx = torch.cat([torch.cdist(c, jet).argmin(dim=1) for c in px.split(65536)])
    return (idx.float() / (levels - 1)).view(B, H, W)


def metric_names(variables):
    names = [f"rmse_{v}" for v in variables] + [f"psnr_{v}" for v in variables]
    if "eta" in variables:
        names += ["eta_iou", "front_err"]
    return names


def field_metrics(gen, ref, variables, threshold=0.5):
    """Per-sample dict of tensors (B,):

    rmse_<var>, psnr_<var>  RGB error of each variable's image (pixel values in [0, 1])
    eta_iou                 IoU of the deposit masks, eta >= threshold after decoding the jet colors
    front_err               |mean front position| error as a fraction of the width; the front of a row
                            is the fraction of its pixels in the deposit (electrode on the left)
    eta is decoded relative to each image's own color scale (step0 autoscales every frame).
    """
    out = {}
    for k, v in enumerate(variables):
        mse = ((gen[:, 3 * k:3 * k + 3] - ref[:, 3 * k:3 * k + 3]) ** 2).mean(dim=(1, 2, 3))
        out[f"rmse_{v}"] = mse.sqrt()
        out[f"psnr_{v}"] = 10 * torch.log10(1.0 / mse.clamp_min(1e-10))
    if "eta" in variables:
        k = list(variables).index("eta")
        g = jet_to_value(gen[:, 3 * k:3 * k + 3]) >= threshold
        r = jet_to_value(ref[:, 3 * k:3 * k + 3]) >= threshold
        inter = (g & r).sum(dim=(-2, -1)).float()
        union = (g | r).sum(dim=(-2, -1)).float()
        out["eta_iou"] = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union))
        out["front_err"] = (g.float().mean(dim=(-2, -1)) - r.float().mean(dim=(-2, -1))).abs()
    return out


# ---------------------------------------------------------------- eta channel and interface-aware training

_LUT = None


def jet_to_value_fast(rgb, levels=64):
    """(B, 3, H, W) jet RGB -> (B, H, W) value via a quantized RGB lookup table (fast, for loading all JPGs)."""
    global _LUT
    if _LUT is None:
        try:
            cmap = matplotlib.colormaps["jet"]
        except AttributeError:  # matplotlib < 3.5
            cmap = cm.get_cmap("jet")
        jet = torch.tensor(cmap(torch.linspace(0, 1, 1024).numpy())[:, :3], dtype=torch.float32)
        q = (torch.arange(levels, dtype=torch.float32) + 0.5) / levels
        grid = torch.stack(torch.meshgrid(q, q, q, indexing="ij"), -1).reshape(-1, 3)
        _LUT = torch.cat([torch.cdist(c, jet).argmin(dim=1) for c in grid.split(16384)]).float() / 1023
    qi = (rgb.clamp(0, 1) * levels).long().clamp(max=levels - 1)
    flat = (qi[:, 0] * levels + qi[:, 1]) * levels + qi[:, 2]
    return _LUT[flat]


def interface_weight(eta, weight, band):
    """eta (B, H, W) in [0, 1] -> (B, 1, H, W): 1 + weight inside the interface (0.1 < eta < 0.9) widened by band pixels."""
    m = ((eta > 0.1) & (eta < 0.9)).float()[:, None]
    if band > 0:
        m = torch.nn.functional.max_pool2d(m, 2 * band + 1, stride=1, padding=band)
    return 1 + weight * m


def soft_morphology(eta, tau=0.05, modes=16):
    """Differentiable morphology of (B, H, W) eta images (rows = y, electrode at column 0).

    area    deposit fraction;  front  mean row front (fraction of each row in the deposit)
    amp     spread of the row fronts across y;  length  interface length / height (1 = flat front)
    spec    log power spectrum of the row-front profile along y, modes 1..modes: the spacing of
            fingers, independent of where along y they sit
    """
    m = torch.sigmoid((eta - 0.5) / tau)
    rows = m.mean(-1)
    length = ((m[:, :, 1:] - m[:, :, :-1]).abs().sum((-2, -1)) + (m[:, 1:] - m[:, :-1]).abs().sum((-2, -1))) / m.shape[-2]
    prof = rows - rows.mean(-1, keepdim=True)
    spec = torch.log1p(100 * torch.fft.rfft(prof, dim=-1).abs() ** 2 / rows.shape[-1])[:, 1:modes + 1]
    return {"area": m.mean((-2, -1)), "front": rows.mean(-1), "amp": rows.std(-1), "length": length, "spec": spec}


MORPH_LOSS_WEIGHTS = {"area": 1.0, "front": 1.0, "amp": 1.0, "length": 0.1, "spec": 0.1}


def morphology_loss(eta_pred, eta_true, tau=0.05, modes=16):
    """(B,) differences of the soft morphology statistics; none of them needs the fingers at the same pixels."""
    a, b = soft_morphology(eta_pred, tau, modes), soft_morphology(eta_true, tau, modes)
    out = 0
    for k, w in MORPH_LOSS_WEIGHTS.items():
        d = (a[k] - b[k]).abs()
        out = out + w * (d.mean(-1) if d.dim() > 1 else d)
    return out
