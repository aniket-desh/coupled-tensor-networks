"""Stage 4a pilot: train the three models on pilot seeds with dense logs of copying, selective copying, predecessor
routing and the local growth-law quantities. Usage (repository root):

    python -m studies.induction_attention.pilot train --model attn2 --seed 0 --lr 1.0 --init 1.0 --steps 40000
    python -m studies.induction_attention.pilot grid --jobs 16      # the pilot grid, one process per run

Each run writes runs/induction_attention/pilot/<tag>/log.jsonl (one record per logged step) and checkpoints
ckpt_<step>.pt every `ckpt_every` steps. Optimizer: plain SGD, constant learning rate, no momentum or weight decay,
fresh i.i.d. batches every step; time t = lr * step (gradient-flow units for the half-MSE). Prompt banks are
seeded separately: training batches from (seed, 1), the discovery bank (gain estimation) from 101, the selection
bank (checkpoint rule, D_0) from 202; the evaluation bank of stage 4b (303) is never touched here.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from . import tf

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs' / 'induction_attention' / 'pilot'
BANK_SEEDS = dict(discovery=101, selection=202, evaluation=303)
N_FAMILIES = 1024


def bank(name, device='cpu', n=N_FAMILIES):
    b = tf.sample(n, torch.Generator().manual_seed(BANK_SEEDS[name]), families=True)  # CPU stream on every device
    return {k: v.to(device) for k, v in b.items()}


def scale_init(model, s):
    """Multiply every attention matrix (W_Q, W_K, W_V, W_O) by s; embeddings and unembedding keep their scale."""
    with torch.no_grad():
        for l in range(model.n_layers):
            for W in (model.WQ[l], model.WK[l], model.WV[l], model.WO[l]):
                W.mul_(s)


def measure(model, banks, gen):
    r = {f'sel_{k}': v for k, v in tf.readout(model, banks['selection']).items()}
    if not math.isfinite(r['sel_probe_loss']):
        return r
    gn = tf.gain(model, banks['discovery'])
    r.update({k: v for k, v in gn.items() if k not in ('G', 'p', 'q')})
    if model.n_layers == 2:
        # the same resampled tokens at every call, so rho differences are not resampling noise
        r.update(tf.routing(model, banks['selection'], torch.Generator(banks['selection']['toks'].device).manual_seed(7)))
    return r


def train(model_name, seed, lr, init, steps, batch=128, log_every=100, ckpt_every=1000, out=None, device='cpu'):
    tag = f'{model_name}_s{seed}_lr{lr:g}_init{init:g}'
    out = Path(out or RUNS / tag)
    out.mkdir(parents=True, exist_ok=True)
    model = tf.build(model_name, seed, device=device)
    scale_init(model, init)
    meta = dict(model=model_name, seed=seed, lr=lr, init=init, steps=steps, batch=batch, log_every=log_every,
                ckpt_every=ckpt_every, n_params=tf.n_params(model), task=tf.TASK, d=model.d, dh=model.dh,
                optimizer='SGD, constant lr, no momentum/weight decay', time='t = lr * step',
                bank_seeds=BANK_SEEDS, n_families=N_FAMILIES, train_gen_seed=[seed, 1])
    json.dump(meta, open(out / 'meta.json', 'w'), indent=1)
    banks = {k: bank(k, device) for k in ('discovery', 'selection')}
    gen = torch.Generator().manual_seed(seed * 1000 + 1)  # data streams on CPU, so runs are device-independent
    mgen = torch.Generator(device).manual_seed(7)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    log = open(out / 'log.jsonl', 'w')
    t0, run_loss = time.time(), 0.0
    for step in range(steps + 1):
        if step % log_every == 0:
            rec = dict(step=step, t=lr * step, train_loss=run_loss / max(1, min(step, log_every)),
                       wall=time.time() - t0, **measure(model, banks, mgen))
            log.write(json.dumps(rec) + '\n'); log.flush()
            run_loss = 0.0
            if not math.isfinite(rec['sel_probe_loss']):
                (out / 'diverged').write_text(str(step))
                break
        if step % ckpt_every == 0:
            torch.save(dict(model=model.state_dict(), step=step, gen=gen.get_state()), out / f'ckpt_{step}.pt')
        if step == steps:
            break
        b = {k: v.to(device) for k, v in tf.sample(batch, gen).items()}
        opt.zero_grad()
        loss = tf.loss_fn(model, b)
        loss.backward()
        opt.step()
        run_loss += loss.item()
    log.close()
    (out / 'done').write_text(str(step))
    return out


# Pilot grid: pilot seeds 0 and 1 only. Horizons in gradient-flow time; steps = horizon / lr.
HORIZON = dict(attn2=10000.0, shift1=3000.0, attn1=3000.0)
GRID = [dict(model=m, seed=s, lr=lr, init=i) for m in ('attn2', 'shift1', 'attn1') for s in (0, 1)
        for lr in (0.1, 0.25) for i in (1.0, 0.3)]
GRID.sort(key=lambda g: -HORIZON[g['model']] / g['lr'])  # longest first


def _one(spec):
    torch.set_num_threads(1)
    root = Path(spec['root'])
    steps = int(round(spec['horizon'] / spec['lr']))
    tag = f"{spec['model']}_s{spec['seed']}_lr{spec['lr']:g}_init{spec['init']:g}"
    try:
        train(spec['model'], spec['seed'], spec['lr'], spec['init'], steps, batch=spec.get('batch', 128),
              device=spec.get('device', 'cpu'), out=root / tag)
    except Exception as e:  # keep the other runs going; the failure is recorded
        (root / 'failures.txt').open('a').write(f'{spec}: {e!r}\n')
    prog = os.environ.get('ORCH_PROGRESS')
    if prog:
        Path(prog).write_text(f"{len(list(root.glob('*/done')))} of {spec['n']} pilot runs finished\n")


def grid(jobs, device='cpu', root=RUNS, horizon=None, specs=None):
    from multiprocessing import get_context
    specs = specs or GRID
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    work = [dict(g, device=device, root=str(root), n=len(specs), horizon=(horizon or HORIZON)[g['model']]) for g in specs]
    with get_context('spawn').Pool(jobs) as p:
        p.map(_one, work, chunksize=1)


def _time_one(args):
    device, steps, k, root = args
    torch.set_num_threads(1)
    out = Path(root) / f'{device}_{k}'
    t0 = time.time()
    train('attn2', 900 + k, 0.25, 1.0, steps, batch=128, log_every=100, ckpt_every=10 ** 9, out=out, device=device)
    return time.time() - t0


def timing(jobs, steps=300, root=RUNS.parent / 'timing'):
    """Wall time of `steps` attn2 steps (batch 128, logging every 100) with 1 and `jobs` processes per device."""
    from multiprocessing import get_context
    res = {}
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for dev in devices:
        for n in sorted({1, max(1, jobs // 2), jobs}):
            t0 = time.time()
            with get_context('spawn').Pool(n) as p:
                walls = p.map(_time_one, [(dev, steps, k, str(root)) for k in range(n)])
            res[f'{dev}_x{n}'] = dict(processes=n, max_wall=max(walls), total=time.time() - t0,
                                      steps_per_s_aggregate=n * steps / (time.time() - t0))
            print(dev, n, res[f'{dev}_x{n}'], flush=True)
    Path(root).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(root) / 'timing.json', 'w'), indent=1)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--model', default='attn2')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1.0)
    ap.add_argument('--init', type=float, default=1.0)
    ap.add_argument('--steps', type=int, default=40000)
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    if a.cmd == 'train':
        train(a.model, a.seed, a.lr, a.init, a.steps, out=a.out, device=a.device)
    elif a.cmd == 'grid':
        dev = a.device
        if dev == 'auto':  # the device with the higher aggregate steps/s at `jobs` processes in the timing step
            tm = json.load(open(RUNS.parent / 'timing' / 'timing.json'))
            best = lambda d: max((v['steps_per_s_aggregate'] for k, v in tm.items() if k.startswith(d) and
                                  v['processes'] == max(x['processes'] for x in tm.values())), default=0)
            dev = 'cuda' if best('cuda') > best('cpu') else 'cpu'
            print('grid device:', dev, flush=True)
        grid(a.jobs, dev)
    elif a.cmd == 'export':  # copy the small per-run logs and metadata into the experiment folder
        import shutil
        dest = Path(a.out)
        for f in list(RUNS.glob('*/log.jsonl')) + list(RUNS.glob('*/meta.json')) + list(RUNS.glob('*/done')) + \
                list(RUNS.glob('*/diverged')) + list(RUNS.glob('failures.txt')) + [RUNS.parent / 'timing' / 'timing.json']:
            if f.exists():
                (dest / f.relative_to(RUNS.parent)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dest / f.relative_to(RUNS.parent))
    elif a.cmd == 'timing':
        timing(a.jobs)
