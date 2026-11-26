"""Evaluate a run on a whole split (default: the test set) in one command.

python evaluate.py --run runs/basev2                      # test split, best_model
python evaluate.py --run runs/basev2 --split val --num-samples 2
python evaluate.py --run runs/basev2 --model final_model --output runs/basev2/eval_final

For every (case, time) of the split in <run>/split.json, --num-samples images are generated and
compared with the simulated JPGs. The test split is never used in training or for best_model.

Baseline "prev_frame": the previous simulated frame of the same case is used as the prediction
for the current one (the first frame uses the next). The model is useful in time only if its
error is clearly below this baseline. Between samples, "spread" is the mean RGB RMSE between
pairs of samples for the same condition (> 0 is expected: the noise term makes the pattern
non-unique).

Outputs in --output (default <run>/eval_<split>):
  summary.json         overall mean / std / median of each metric, baseline, spread, setup
  per_case.csv         one row per case: mean metrics and baseline
  per_sample.csv       one row per (case, time, sample)
  metrics_vs_time.png  each metric over time, all cases, model vs baseline
  worst_cases.png      generated vs simulated images of the worst samples
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import DDIMScheduler

from data import CondNormalizer, decode, load_case
from metrics import field_metrics, metric_names
from model import ParamDiffusion, sample
from plots import plot_comparison


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="training output folder")
    p.add_argument("--model", default="best_model", help="best_model, final_model, or a model folder")
    p.add_argument("--split", choices=["test", "val", "train"], default="test")
    p.add_argument("--data", help="data folder (default: --data of the training run)")
    p.add_argument("--num-samples", type=int, default=4, help="samples per (case, time)")
    p.add_argument("--steps", type=int, default=50, help="DDIM steps")
    p.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance scale (1 = off)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--worst", type=int, default=6, help="samples shown in worst_cases.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output")
    return p.parse_args()


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"mean": None, "std": None, "median": None, "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v)), "n": int(len(v))}


def badness(row, names):
    """Ranking score for worst_cases: deposit shape when eta is present, else the first RMSE."""
    return (1 - row["eta_iou"]) + row["front_err"] if "eta_iou" in names else row[names[0]]


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(args.run, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(args.run, "normalizers.json")) as f:
        d = json.load(f)
    with open(os.path.join(args.run, "split.json")) as f:
        split = json.load(f)
    if args.split not in split or not split[args.split]:
        raise SystemExit(f"{args.run}/split.json has no '{args.split}' cases "
                         "(runs trained before the test split was added have none; retrain)")
    variables, cond_norm = d["variables"], CondNormalizer.from_dict(d["cond"])
    data_root = args.data or cfg["data"]
    model_dir = args.model if os.path.isdir(args.model) else os.path.join(args.run, args.model)
    model = ParamDiffusion.from_pretrained(model_dir).to(device).eval()
    ddim = DDIMScheduler.from_pretrained(os.path.join(args.run, "scheduler"))
    size = model.config.sample_size
    names = metric_names(variables)
    out_dir = args.output or os.path.join(args.run, f"eval_{args.split}")
    os.makedirs(out_dir, exist_ok=True)

    g = torch.Generator(device=device).manual_seed(args.seed)
    rows, base_rows, spreads, worst = [], [], [], []
    cases = split[args.split]
    n_total = sum(len(ts) for ts in cases.values())
    done = 0
    for ci, (case, want) in enumerate(cases.items()):
        frames, times, params = load_case(os.path.join(data_root, case), size, variables)
        idx = [int(np.argmin(np.abs(times - t))) for t in want]
        bad = [t for t, j in zip(want, idx) if abs(times[j] - t) > 1e-6 * max(1.0, abs(t))]
        if bad:
            raise ValueError(f"{case}: split times {bad[:5]} have no JPG in {data_root}/{case}")
        p = cond_norm.params(params)

        # Baseline: previous simulated frame (next frame for the first one).
        prev = [j - 1 if j > 0 else min(1, len(times) - 1) for j in idx]
        bm = field_metrics(frames[prev], frames[idx], variables)
        for k, (t, j) in enumerate(zip(want, idx)):
            base_rows.append({"case": case, "time": t, **{n: bm[n][k].item() for n in names}})

        # (time index, sample) conditions, generated in batches.
        conds = [(k, s) for k in range(len(idx)) for s in range(args.num_samples)]
        gen = []
        for b in range(0, len(conds), args.batch_size):
            chunk = conds[b:b + args.batch_size]
            x = sample(model, ddim, p.expand(len(chunk), -1),
                       cond_norm.time([want[k] for k, _ in chunk]), args.steps, args.guidance, generator=g)
            gen.append(decode(x.float().cpu()))
            done += len(chunk)
            print(f"[{ci + 1}/{len(cases)}] {case}: {done}/{n_total * args.num_samples} images", flush=True)
        gen = torch.cat(gen)
        ref = frames[[idx[k] for k, _ in conds]]
        m = field_metrics(gen, ref, variables)
        for i, (k, s) in enumerate(conds):
            row = {"case": case, "time": want[k], "sample": s, **{n: m[n][i].item() for n in names}}
            rows.append(row)
            item = (badness(row, names), len(rows), gen[i].numpy(), ref[i].numpy(), f"{case} t={want[k]:g} s{s}")
            (heapq.heappush if len(worst) < args.worst else heapq.heappushpop)(worst, item)

        if args.num_samples > 1:
            G = gen.view(len(idx), args.num_samples, -1)
            for k in range(len(idx)):
                dist = torch.cdist(G[k], G[k]) / G.shape[-1] ** 0.5
                iu = torch.triu_indices(args.num_samples, args.num_samples, 1)
                spreads.append(dist[iu[0], iu[1]].mean().item())

    # Tables.
    with open(os.path.join(out_dir, "per_sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["case", "time", "sample"] + names)
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(out_dir, "per_case.csv"), "w", newline="") as f:
        fields = ["case", "num_times"] + names + [f"baseline_{n}" for n in names]
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for case in cases:
            r = [x for x in rows if x["case"] == case]
            b = [x for x in base_rows if x["case"] == case]
            w.writerow({"case": case, "num_times": len(b),
                        **{n: np.mean([x[n] for x in r]) for n in names},
                        **{f"baseline_{n}": np.mean([x[n] for x in b]) for n in names}})

    summary = {
        "run": args.run, "model": model_dir, "split": args.split,
        "num_cases": len(cases), "num_times": len(base_rows), "num_samples_per_time": args.num_samples,
        "ddim_steps": args.steps, "guidance": args.guidance,
        "single_case_run": len(split.get("train", {})) == 1,
        "metrics": {n: stats([r[n] for r in rows]) for n in names},
        "baseline_prev_frame": {n: stats([r[n] for r in base_rows]) for n in names},
        "sample_spread_rgb_rmse": stats(spreads) if spreads else None,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_vs_time(os.path.join(out_dir, "metrics_vs_time.png"), rows, base_rows, names)
    worst = sorted(worst, reverse=True)
    if worst:
        plot_comparison(os.path.join(out_dir, "worst_cases.png"), np.stack([w[2] for w in worst]), variables,
                        np.stack([w[3] for w in worst]), [w[4] for w in worst])

    print(f"\n{args.split}: {len(cases)} cases, {len(base_rows)} times x {args.num_samples} samples")
    print(f"{'metric':<12}{'model mean':>12}{'std':>10}{'prev_frame':>12}")
    for n in names:
        s, b = summary["metrics"][n], summary["baseline_prev_frame"][n]
        print(f"{n:<12}{s['mean']:>12.4g}{s['std']:>10.3g}{b['mean']:>12.4g}")
    if summary["single_case_run"]:
        print("single-case run: the test set measures interpolation in time only, not new parameters")
    print(f"outputs in {out_dir}")


def plot_vs_time(path, rows, base_rows, names):
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.2), squeeze=False)
    t = np.array([r["time"] for r in rows])
    tb = np.array([r["time"] for r in base_rows])
    ut = np.unique(tb)
    for ax, n in zip(axes[0], names):
        v = np.array([r[n] for r in rows])
        ax.scatter(t, v, s=6, alpha=0.3, color="C0", label="model samples")
        ax.plot(ut, [v[t == x].mean() for x in ut], "-", color="C0", lw=1.5, label="model mean")
        vb = np.array([r[n] for r in base_rows])
        ax.plot(ut, [vb[tb == x].mean() for x in ut], "--", color="C3", lw=1.2, label="prev_frame")
        ax.set_title(n, fontsize=9); ax.set_xlabel("time"); ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
