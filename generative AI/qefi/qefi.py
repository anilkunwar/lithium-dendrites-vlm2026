#!/usr/bin/env python3
"""Conditional diffusion inference of concentration from phase-field morphology."""
import argparse
import base64
import json
import math
import random
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def discover(root, target_source='npy'):
    cases = {}
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f'Data directory does not exist: {root}')
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory / 'params.json').exists():
            continue
        frames = []
        if target_source == 'jpg':
            candidates = (directory / 'image_files' / 'eta').glob('eta_t*.jpg')
            for path in candidates:
                try:
                    time = float(path.stem[len('eta_t'):])
                except ValueError:
                    continue
                concentration = directory / 'image_files' / 'c' / ('c_t' + path.name[len('eta_t'):])
                if math.isfinite(time) and concentration.is_file():
                    frames.append((time, str(path.resolve())))
        else:
            for path in (directory / 'npy_files').glob('*.npy'):
                try:
                    time = float(path.stem)
                    if math.isfinite(time):
                        frames.append((time, str(path.resolve())))
                except ValueError:
                    continue
        if frames:
            frames.sort()
            if len({t for t, _ in frames}) != len(frames):
                raise ValueError(f'duplicate times in {directory}')
            cases[directory.name] = {'frames': frames, 'params': json.loads((directory / 'params.json').read_text())}
    if not cases:
        pattern = ('image_files/eta/eta_t*.jpg and matching image_files/c/c_t*.jpg'
                   if target_source == 'jpg' else 'npy_files/<time>.npy')
        raise ValueError(f'No cases with params.json and {pattern} were found under {root}')
    return cases


_JET_LUT = None

def decode_jet(path, size=256):
    """Approximate normalized jet value; JPEG colors are not absolute field values."""
    global _JET_LUT
    if _JET_LUT is None:
        import matplotlib.cm as cm
        from scipy.spatial import cKDTree
        colors = cm.get_cmap('jet')(np.linspace(0, 1, 1024))[:, :3] * 255
        q = (np.arange(64) + .5) * 4
        grid = np.stack(np.meshgrid(q, q, q, indexing='ij'), axis=-1).reshape(-1, 3)
        _, indices = cKDTree(colors).query(grid)
        _JET_LUT = (indices / 1023).astype(np.float32)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert('RGB').resize((size, size), Image.BILINEAR), dtype=np.int32)
    quant = rgb * 64 // 256
    indices = (quant[..., 0] * 64 + quant[..., 1]) * 64 + quant[..., 2]
    return _JET_LUT[indices][::-1].copy()


def load_frame(path):
    path = Path(path)
    if path.suffix.lower() == '.jpg':
        cpath = path.parent.parent / 'c' / ('c_t' + path.name[len('eta_t'):])
        return np.stack((decode_jet(path), decode_jet(cpath)), axis=-1)
    a = np.load(path, allow_pickle=False)
    if a.ndim != 3 or a.shape[-1] < 2 or not np.isfinite(a[..., :2]).all():
        raise ValueError(f'{path}: expected finite (H,W,C>=2) array with channels eta,c')
    return a.astype(np.float32)


def split_cases(cases, group_file, seed):
    names = list(cases)
    groups = json.loads(Path(group_file).read_text()) if group_file else {n: n for n in names}
    if set(groups) != set(names):
        raise ValueError('Group JSON must map every discovered case name, and no others, to a group ID')
    if any(not isinstance(groups[n], str) or not groups[n] for n in names):
        raise ValueError('Group IDs must be nonempty strings')
    ids = sorted(set(groups.values()))
    if len(ids) < 3:
        raise ValueError('At least 3 independent case groups are required for train/validation/test')
    random.Random(seed).shuffle(ids)
    ntest = max(1, round(len(ids) * .15))
    nval = max(1, round(len(ids) * .15))
    if ntest + nval >= len(ids):
        ntest, nval = 1, 1
    assignments = {'test': ids[:ntest], 'val': ids[ntest:ntest+nval], 'train': ids[ntest+nval:]}
    return {role: [n for n in names if groups[n] in group_ids] for role, group_ids in assignments.items()}


def param_vector(params, names):
    try:
        a = np.array([float(params[n]) for n in names], dtype=np.float32)
    except (KeyError, ValueError, TypeError) as e:
        raise ValueError(f'missing or nonnumeric requested parameter: {e}') from e
    if not np.isfinite(a).all():
        raise ValueError('parameter values must be finite')
    return a


def items(cases, names, history):
    return [(n, i) for n in names for i in range(history - 1, len(cases[n]['frames']))]


def example(cases, name, i, config):
    case = cases[name]
    h = config['history']
    frames = [load_frame(case['frames'][j][1]) for j in range(i-h+1, i+1)]
    if any(f.shape[:2] != frames[-1].shape[:2] for f in frames):
        raise ValueError(f'inconsistent frame shapes in {name}')
    if config.get('input_source', 'npy') == 'jpg':
        images = []
        for j in range(i-h+1, i+1):
            time = case['frames'][j][0]
            # Converter names images with six decimal places.
            frame_path = Path(case['frames'][j][1])
            image_path = (frame_path if frame_path.suffix.lower() == '.jpg' else
                          frame_path.parent.parent / 'image_files' / 'eta' / f'eta_t{time:.6f}.jpg')
            if not image_path.is_file():
                raise FileNotFoundError(f'No paired morphology JPG for {name} time {time}: {image_path}')
            with Image.open(image_path) as im:
                im = im.convert('RGB').resize((frames[-1].shape[1], frames[-1].shape[0]), Image.BILINEAR)
                # Images start at the top; numerical arrays start at ymin.
                images.append(np.asarray(im, dtype=np.float32)[::-1].transpose(2, 0, 1) / 255.)
        eta = np.concatenate(images, axis=0)
    else:
        eta = np.stack([f[..., 0] for f in frames])
    c = frames[-1][..., 1][None]
    rawp = param_vector(case['params'], config['params'])
    p = (rawp - np.array(config['pmean'], dtype=np.float32)) / np.array(config['pstd'], dtype=np.float32)
    time = (case['frames'][i][0] - config['tmean']) / config['tstd']
    spatial = np.broadcast_to(np.r_[p, np.float32(time)][:, None, None], (len(p)+1, *eta.shape[1:]))
    cond = torch.from_numpy(np.concatenate([eta, spatial], axis=0).copy())
    target = torch.from_numpy((c - config['cmean']) / config['cstd'])
    if config['size']:
        cond = F.interpolate(cond[None], size=(config['size'], config['size']), mode='bilinear', align_corners=False)[0]
        target = F.interpolate(target[None], size=(config['size'], config['size']), mode='bilinear', align_corners=False)[0]
    return cond, target


class Denoiser(nn.Module):
    def __init__(self, channels, width=48):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels+2, width, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, x, cond, t):
        tm = t[:, None, None, None].expand(-1, 1, *x.shape[-2:])
        return self.net(torch.cat((x, cond, tm), dim=1))


def schedule(steps, device, name='cosine'):
    if name == 'linear_legacy':
        beta = torch.linspace(1e-4, .02, steps, device=device)
    elif name == 'cosine':
        t = torch.linspace(0, 1, steps + 1, dtype=torch.float64, device=device)
        abar = torch.cos((t + .008) / 1.008 * math.pi / 2).square()
        abar = abar / abar[0]
        beta = (1 - abar[1:] / abar[:-1]).clamp(0, .999).float()
    else:
        raise ValueError(f'Unknown noise schedule: {name}')
    alpha = 1-beta
    return beta, alpha, torch.cumprod(alpha, 0)


def loss_for(model, cond, target, steps, device, schedule_name):
    _, _, abar = schedule(steps, device, schedule_name)
    t = torch.randint(0, steps, (len(target),), device=device)
    noise = torch.randn_like(target)
    a = abar[t, None, None, None]
    pred = model(a.sqrt()*target + (1-a).sqrt()*noise, cond, t.float()/(steps-1))
    return F.mse_loss(pred, noise)


@torch.no_grad()
def sample(model, cond, count, steps, device, schedule_name, x0_bounds=None):
    beta, alpha, abar = schedule(steps, device, schedule_name)
    cond = cond[None].to(device).repeat(count, 1, 1, 1)
    x = torch.randn((count, 1, *cond.shape[-2:]), device=device)
    for t in reversed(range(steps)):
        ts = torch.full((count,), t/(steps-1), device=device)
        eps = model(x, cond, ts)
        if x0_bounds is None:
            mean = (x - beta[t]/torch.sqrt(1-abar[t])*eps)/torch.sqrt(alpha[t])
        else:
            x0 = ((x - torch.sqrt(1-abar[t])*eps) / torch.sqrt(abar[t])).clamp(*x0_bounds)
            prev = abar[t-1] if t else torch.ones((), device=device)
            mean = (beta[t]*torch.sqrt(prev)*x0 + (1-prev)*torch.sqrt(alpha[t])*x) / (1-abar[t])
        if t:
            variance = beta[t]*(1-abar[t-1])/(1-abar[t])
            x = mean + variance.sqrt()*torch.randn_like(x)
        else:
            x = mean
    return x[:, 0].cpu().numpy()


def device_of(name):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if args.steps < 2 or args.history < 1 or args.epochs < 1 or args.batch_size < 1 or args.size < 0:
        raise ValueError('steps >= 2, history >= 1, epochs >= 1, batch size >= 1 and size >= 0 are required')
    out = Path(args.output)
    if any((out / name).exists() for name in ('best.pt', 'config.json', 'history.json')):
        raise FileExistsError(f'Output {out} contains a training run; choose a new --output directory')
    target_source = args.target_source
    if target_source == 'auto':
        target_source = 'npy'
        try:
            cases = discover(args.data, 'npy')
        except ValueError as exc:
            if args.input_source != 'jpg' or not str(exc).startswith('No cases with'):
                raise
            target_source = 'jpg'
            cases = discover(args.data, 'jpg')
    else:
        cases = discover(args.data, target_source)
    if target_source == 'jpg':
        if args.input_source != 'jpg':
            raise ValueError('JPG-only data requires --input-source jpg')
        print('WARNING: JPG targets are decoded per-frame relative jet values, not absolute concentrations.', flush=True)
    split = split_cases(cases, args.groups, args.seed)
    train_items = items(cases, split['train'], args.history)
    val_items = items(cases, split['val'], args.history)
    if not train_items or not val_items or not items(cases, split['test'], args.history):
        raise ValueError('Every split must contain at least one frame with enough history')
    names = [s for s in args.params.split(',') if s]
    ps = np.stack([param_vector(cases[n]['params'], names) for n in split['train']])
    times = np.array([cases[n]['frames'][i][0] for n, i in train_items])
    # Streaming moments avoid retaining every training frame in memory.
    count = 0; total = 0.; sumsq = 0.
    case_sums = {}; case_counts = {}
    for n, i in train_items:
        c = load_frame(cases[n]['frames'][i][1])[..., 1].astype(np.float64)
        count += c.size; total += c.sum(); sumsq += np.square(c).sum()
        frame = torch.from_numpy(c)[None, None]
        if args.size:
            frame = F.interpolate(frame, size=(args.size, args.size), mode='bilinear', align_corners=False)
        arr = frame[0, 0].numpy()
        if case_sums and arr.shape != next(iter(case_sums.values())).shape:
            raise ValueError('Training fields must have the same size for the mean-field baseline; use --size')
        case_sums[n] = case_sums.get(n, np.zeros_like(arr)) + arr
        case_counts[n] = case_counts.get(n, 0) + 1
    cm = float(total/count); cs = max(float(np.sqrt(max(sumsq/count-cm*cm, 0))), 1e-8)
    baseline = np.mean([case_sums[n] / case_counts[n] for n in case_sums], axis=0).astype(np.float32)
    pstd = ps.std(0); pstd[pstd < 1e-8] = 1
    config = {'history': args.history, 'params': names, 'pmean': ps.mean(0).tolist(), 'pstd': pstd.tolist(),
              'tmean': float(times.mean()), 'tstd': max(float(times.std()), 1e-8), 'cmean': cm, 'cstd': cs,
              'input_source': args.input_source, 'target_source': target_source, 'schedule': 'cosine', 'clip_relative_x0': target_source == 'jpg', 'size': args.size, 'steps': args.steps, 'width': args.width, 'seed': args.seed,
              'data_root': str(Path(args.data).resolve()), 'split': split}
    out.mkdir(parents=True, exist_ok=True)
    save_json(out/'config.json', config)
    _, _, abar = schedule(args.steps, torch.device('cpu'), config['schedule'])
    print(f"Noise schedule: {config['schedule']}, final alpha_bar={abar[-1].item():.3g}", flush=True)
    dev = device_of(args.device)
    model = Denoiser(args.history * (3 if args.input_source == 'jpg' else 1) + len(names) + 1, args.width).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = float('inf'); log = []
    for epoch in range(args.epochs):
        random.shuffle(train_items); model.train(); losses = []
        for start in range(0, len(train_items), args.batch_size):
            batch = [example(cases, n, i, config) for n, i in train_items[start:start+args.batch_size]]
            cond, target = (torch.stack(xs).to(dev) for xs in zip(*batch))
            opt.zero_grad(); loss = loss_for(model, cond, target, args.steps, dev, config['schedule'])
            loss.backward(); opt.step(); losses.append(loss.item())
        model.eval(); vals = []
        # Fixed validation noise makes validation losses comparable between epochs.
        torch.manual_seed(args.seed + 8192)
        with torch.no_grad():
            for n, i in val_items:
                cond, target = example(cases, n, i, config)
                vals.append(loss_for(model, cond[None].to(dev), target[None].to(dev), args.steps, dev, config['schedule']).item())
        row = {'epoch': epoch+1, 'train_loss': float(np.mean(losses)), 'val_loss': float(np.mean(vals))}
        log.append(row); save_json(out/'history.json', log)
        print(json.dumps(row), flush=True)
        if row['val_loss'] < best:
            best = row['val_loss']; torch.save({'model': model.state_dict(), 'config': config, 'baseline_mean': torch.from_numpy(baseline)}, out/'best.pt')
        torch.manual_seed(args.seed + epoch + 1)
    print(f'Best checkpoint: {out / "best.pt"}')


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint['config']
    model = Denoiser(config['history'] * (3 if config.get('input_source', 'npy') == 'jpg' else 1) + len(config['params']) + 1, config['width']).to(device)
    model.load_state_dict(checkpoint['model']); model.eval()
    return model, config, checkpoint.get('baseline_mean')


def evaluate(args):
    if args.samples < 2:
        raise ValueError('At least 2 samples are needed for interval evaluation')
    dev = device_of(args.device); model, config, baseline = load_model(args.checkpoint, dev)
    schedule_name = config.get('schedule', 'linear_legacy')
    if schedule_name == 'linear_legacy':
        print('WARNING: Legacy checkpoint uses the original linear schedule; retrain with the cosine schedule.', flush=True)
    if baseline is not None:
        baseline = baseline.cpu().numpy()
    torch.manual_seed(args.seed)
    cases = discover(args.data or config['data_root'], config.get('target_source', 'npy'))
    if config.get('target_source') == 'jpg':
        print('WARNING: Metrics are for per-frame relative jet values, not absolute concentration.', flush=True)
    names = config['split'][args.split]
    missing = set(names) - set(cases)
    if missing:
        raise ValueError(f'Cases missing from data root: {sorted(missing)}')
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, i in items(cases, names, config['history']):
        cond, target = example(cases, n, i, config)
        bounds = None
        if config.get('clip_relative_x0', False):
            bounds = ((0-config['cmean'])/config['cstd'], (1-config['cmean'])/config['cstd'])
        generated = sample(model, cond, args.samples, config['steps'], dev, schedule_name, bounds)*config['cstd']+config['cmean']
        truth = target[0].numpy()*config['cstd']+config['cmean']
        eta = torch.from_numpy(load_frame(cases[n]['frames'][i][1])[..., 0])[None, None]
        if config['size']:
            eta = F.interpolate(eta, size=(config['size'], config['size']), mode='bilinear', align_corners=False)
        eta = eta[0, 0].numpy()
        mask = eta < .5
        if not mask.any():
            continue
        mean = generated.mean(0); lo, hi = np.quantile(generated, [.05, .95], axis=0)
        row = {'case': n, 'time': cases[n]['frames'][i][0], 'electrolyte_pixels': int(mask.sum()),
               'mae': float(np.abs(mean-truth)[mask].mean()),
               'rmse': float(np.sqrt(np.square(mean-truth)[mask].mean())),
               'coverage_90': float(((truth >= lo) & (truth <= hi))[mask].mean()),
               'width_90': float((hi-lo)[mask].mean())}
        if baseline is not None:
            if baseline.shape != truth.shape:
                raise ValueError('Training mean field and evaluation shapes differ')
            row['baseline_mae'] = float(np.abs(baseline-truth)[mask].mean())
            row['baseline_rmse'] = float(np.sqrt(np.square(baseline-truth)[mask].mean()))
        rows.append(row)
        caseout = out/n; caseout.mkdir(exist_ok=True)
        np.savez_compressed(caseout/f'{i:05d}.npz', eta=eta, truth=truth, samples=generated, mean=mean, lower=lo, upper=hi, time=row['time'], target_source=config.get('target_source', 'npy'))
        print(json.dumps(row), flush=True)
    if not rows:
        raise ValueError('No frames with electrolyte pixels were evaluated')
    # Case-balanced summaries avoid treating highly sampled cases as independent cases.
    metric_names = ['mae', 'rmse', 'coverage_90', 'width_90']
    if baseline is not None:
        metric_names += ['baseline_mae', 'baseline_rmse']
    bycase = {}
    for n in sorted({r['case'] for r in rows}):
        rr = [r for r in rows if r['case'] == n]
        bycase[n] = {k: float(np.mean([r[k] for r in rr])) for k in metric_names}
    summary = {k: float(np.mean([r[k] for r in bycase.values()])) for k in metric_names}
    save_json(out/'metrics.json', {'split': args.split, 'samples': args.samples, 'per_frame': rows, 'per_case': bycase, 'case_balanced_mean': summary})
    print('Case-balanced mean:', json.dumps(summary))


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(args.result, allow_pickle=False) as data:
        relative = 'target_source' in data and str(data['target_source']) == 'jpg'
        reference = 'Decoded relative c' if relative else 'True concentration'
        fields = [('Morphology eta', data['eta']), (reference, data['truth']),
                  ('Generated mean', data['mean']), ('90% interval width', data['upper']-data['lower'])]
        vmin = min(float(data['truth'].min()), float(data['mean'].min()))
        vmax = max(float(data['truth'].max()), float(data['mean'].max()))
        fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
        for ax, (title, field) in zip(axes, fields):
            kw = {'vmin': vmin, 'vmax': vmax} if title in (reference, 'Generated mean') else {}
            im = ax.imshow(field, origin='lower', cmap='viridis', **kw)
            ax.set_title(title); ax.set_xlabel('grid x'); ax.set_ylabel('grid y')
            fig.colorbar(im, ax=ax, shrink=.75)
        fig.savefig(args.output, dpi=150); plt.close(fig)
    print(f'Saved {args.output}')


def qwen(args):
    # Only morphology and metadata are shared: the hidden truth and generated fields are not sent.
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = Path(args.frame)
    fig, ax = plt.subplots(figsize=(5, 5))
    if path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
        with Image.open(path) as im:
            img = np.asarray(im.convert('RGB'))
        ax.imshow(img, origin='upper')
        ax.set_title('Morphology image; origin upper-left')
        origin = 'upper left'
    else:
        frame = load_frame(path)
        ax.imshow(frame[..., 0], origin='lower', vmin=0, vmax=1, cmap='gray')
        ax.set_title('Morphology eta; origin lower-left')
        origin = 'lower left'
    ax.set_xlabel('grid x'); ax.set_ylabel('grid y')
    buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=120, bbox_inches='tight'); plt.close(fig)
    payload = {'model': args.model, 'stream': False, 'messages': [{'role': 'user',
        'content': ('Inspect this phase-field morphology. Identify visible candidate tips and propose up to three measurable regions for investigating concentration depletion. '
                    f'Give domain coordinates as fractions from the {origin}, state uncertainty, and do not claim to observe concentration or causation. '
                    'Return concise JSON with observations, candidate_regions, and limitations. Research question: ' + args.question),
        'images': [base64.b64encode(buf.getvalue()).decode()]}]}
    req = urllib.request.Request(args.url.rstrip('/')+'/api/chat', json.dumps(payload).encode(), {'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            result = json.load(response)
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f'Ollama request failed: {e}') from e
    content = result.get('message', {}).get('content', '')
    Path(args.output).write_text(content+'\n')
    print(content)
    print('Qwen suggestions are unverified; inspect coordinates and quantify against numerical fields.')


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train'); t.add_argument('--data', required=True); t.add_argument('--output', required=True)
    t.add_argument('--groups', help='JSON map of case name to independent experiment family')
    t.add_argument('--params', default='', help='comma-separated known numeric parameter names; default: none')
    t.add_argument('--target-source', choices=['auto', 'npy', 'jpg'], default='auto', help='auto uses npy if found, otherwise paired JPGs; jpg yields relative values only')
    t.add_argument('--input-source', choices=['npy', 'jpg'], default='npy', help='morphology source; targets may be paired npy or JPG')
    t.add_argument('--history', type=int, default=1); t.add_argument('--size', type=int, default=64, help='resize grid; 0 retains original dimensions')
    t.add_argument('--steps', type=int, default=100); t.add_argument('--width', type=int, default=48)
    t.add_argument('--epochs', type=int, default=30); t.add_argument('--batch-size', type=int, default=4)
    t.add_argument('--lr', type=float, default=1e-3); t.add_argument('--seed', type=int, default=0); t.add_argument('--device', default='auto'); t.set_defaults(func=train)
    e = sub.add_parser('evaluate'); e.add_argument('--checkpoint', required=True); e.add_argument('--data'); e.add_argument('--output', required=True)
    e.add_argument('--split', choices=['train','val','test'], default='test'); e.add_argument('--samples', type=int, default=20)
    e.add_argument('--seed', type=int, default=123); e.add_argument('--device', default='auto'); e.set_defaults(func=evaluate)
    v = sub.add_parser('plot'); v.add_argument('--result', required=True); v.add_argument('--output', required=True); v.set_defaults(func=plot)
    q = sub.add_parser('qwen'); q.add_argument('--frame', required=True); q.add_argument('--model', required=True)
    q.add_argument('--question', default='Where should concentration be measured to study tip depletion?')
    q.add_argument('--url', default='http://localhost:11434'); q.add_argument('--timeout', type=int, default=180)
    q.add_argument('--output', required=True); q.set_defaults(func=qwen)
    args = p.parse_args(); args.func(args)


if __name__ == '__main__':
    main()
