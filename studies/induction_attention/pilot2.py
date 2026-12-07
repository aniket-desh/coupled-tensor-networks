"""Pilot 2, steps 1-3: retrain under the exchangeable sampler (and, as the paired control, pilot 1's sampler) on
development seeds, logging the readouts of steps 2 and 3 at every log. Usage (repository root):

    python -m studies.induction_attention.pilot2 train --model attn2 --seed 0 --lr 0.1 --init 1 --exch 1
    python -m studies.induction_attention.pilot2 grid --jobs 16
    python -m studies.induction_attention.pilot2 export --out studies/induction_attention/pilot2/results

Each run writes runs/induction_attention/pilot2/<tag>/log.jsonl, meta.json and ckpt_<step>.pt at every log while D
on the selection bank is below 0.3 (dense checkpoints before onset), plus the last step. Optimizer and time as in
pilot 1: plain SGD, constant lr, batch 128 of fresh prompts from the stream seeded by seed * 1000 + 1, t = lr * step.
Banks (exchangeable, tf2.exch_bank, 1024 layouts x 8 prompts): discovery 2111 (gain, growth decomposition: D and L
on the same fixed bank), selection 2121 (C, D, routing, patching). Bank 3131 is reserved for step 4's fresh seeds.
Pilot 1's selection bank (202) is also read (D_old) for comparison; pilot 1's evaluation bank (303) and model seeds
>= 10 are not touched (fresh seeds 100-119 are step 4's).
A run stops at its horizon or once D_sel >= 0.4 has held for 10 consecutive logs (well past D* = 0.05 and 0.25).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from . import tf, tf2
from .pilot import bank as old_bank, scale_init

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs' / 'induction_attention' / 'pilot2'
BANK_SEEDS = dict(discovery=2111, selection=2121, fresh_eval=3131)
N_LAYOUTS = 1024
DEV_SEEDS = range(10)


def bank(name, device='cpu', n=N_LAYOUTS, allow_reserved=False):
    assert name != 'fresh_eval' or allow_reserved, 'reserved for step 4 fresh seeds'
    b = tf2.exch_bank(n, torch.Generator().manual_seed(BANK_SEEDS[name]))
    return {k: v.to(device) for k, v in b.items()}


def flat_growth(gr):
    r = dict(gD=gr['D'], gL=gr['L'], dDdt=gr['dDdt'])
    for k, v in gr['coarse'].items():
        for q, x in v.items():
            r[f'gc_{k}_{q}'] = x
    for k, v in gr['fine'].items():
        r[f'gf_{k}'] = v['total']
        r[f'gf_{k}_gD2'] = v['gD2']
    if 'validation' in gr:
        r['val'] = gr['validation']
    return r


def measure(model, banks, validate=False, light=False):
    r = {f'sel_{k}': v for k, v in tf2.readout8(model, banks['selection']).items()}
    if not math.isfinite(r['sel_probe_loss']):
        return r
    if light:  # step 4 branches: C, D (selection and discovery banks) and the gain only
        r['gD'] = tf2.readout8(model, banks['discovery'])['D']
        if 'fresh_eval' in banks:
            r['eval_D'] = tf2.readout8(model, banks['fresh_eval'])['D']
        g = tf.gain(model, banks['discovery'])
        r.update(g=g['g'], lam=g['lam'])
        return r
    r['D_old'] = tf.readout(model, banks['old_selection'])['D']
    gn = tf.gain(model, banks['discovery'])
    r.update({k: v for k, v in gn.items() if k not in ('G', 'p', 'q')})
    r.update(flat_growth(tf2.growth(model, banks['discovery'], etas=(0.1, 0.01) if validate else ())))
    if model.n_layers == 2:
        dev = banks['selection']['toks'].device
        r.update(tf2.routing_tm(model, banks['selection'], torch.Generator(dev).manual_seed(7)))
        r.update(tf2.patch_D(model, banks['selection'], torch.Generator(dev).manual_seed(8)))
        r.update(tf.routing(model, banks['old_selection'], torch.Generator(dev).manual_seed(7)))  # pilot 1's index
    return r


def train(model_name, seed, lr, init, horizon, exch, batch=128, log_every=100, val_every=5, out=None, device='cpu',
          ckpt_below=0.3, stop_D=0.4, stop_logs=10, start=None, freeze=(), tag=None, light=False, trigger=None,
          fresh_eval=False):
    """trigger: stop at the first log with D_sel >= trigger and checkpoint there (step 4 fresh trunks).
    fresh_eval: also log D on the reserved bank 3131 (step 4 fresh seeds only)."""
    """start: optional checkpoint path to resume from (its step and data-stream state are restored);
    freeze: parameter-name prefixes kept fixed (step 4 branches)."""
    tag = tag or f"{model_name}_s{seed}_lr{lr:g}_init{init:g}_{'exch' if exch else 'old'}"
    out = Path(out or RUNS / tag)
    out.mkdir(parents=True, exist_ok=True)
    model = tf.build(model_name, seed, device=device)
    scale_init(model, init)
    gen = torch.Generator().manual_seed(seed * 1000 + 1)
    step0 = 0
    if start is not None:
        ck = torch.load(start)
        model.load_state_dict(ck['model'])
        gen.set_state(ck['gen'])
        step0 = ck['step']
    frozen = [n for n, p in model.named_parameters() if any(n.startswith(f) for f in freeze)]
    for n, p in model.named_parameters():
        p.requires_grad_(n not in frozen)
    steps = int(round(horizon / lr))
    meta = dict(model=model_name, seed=seed, lr=lr, init=init, horizon=horizon, steps=steps, exch=exch, batch=batch,
                log_every=log_every, n_params=tf.n_params(model), task=tf.TASK, d=model.d, dh=model.dh,
                optimizer='SGD, constant lr, no momentum/weight decay', time='t = lr * step', bank_seeds=BANK_SEEDS,
                n_layouts=N_LAYOUTS, train_gen_seed=seed * 1000 + 1, start=str(start) if start else None,
                start_step=step0, frozen=frozen, stop=f'D_sel >= {stop_D} for {stop_logs} logs', trigger=trigger,
                fresh_eval=fresh_eval)
    json.dump(meta, open(out / 'meta.json', 'w'), indent=1)
    banks = {k: bank(k, device) for k in ('discovery', 'selection')}
    banks['old_selection'] = old_bank('selection', device)
    if fresh_eval:
        banks['fresh_eval'] = bank('fresh_eval', device, allow_reserved=True)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr)
    log = open(out / 'log.jsonl', 'w')
    t0, run_loss, above, nlog = time.time(), 0.0, 0, 0
    for step in range(step0, steps + 1):
        if step % log_every == 0:
            rec = dict(step=step, t=lr * step, train_loss=run_loss / max(1, min(step - step0, log_every)),
                       wall=time.time() - t0, **measure(model, banks, validate=nlog % val_every == 0, light=light))
            nlog += 1
            log.write(json.dumps(rec) + '\n'); log.flush()
            run_loss = 0.0
            if not math.isfinite(rec['sel_probe_loss']):
                (out / 'diverged').write_text(str(step))
                break
            if rec['sel_D'] < ckpt_below:
                torch.save(dict(model=model.state_dict(), step=step, gen=gen.get_state()), out / f'ckpt_{step}.pt')
            if trigger is not None and rec['sel_D'] >= trigger:
                (out / 'trigger').write_text(str(step))
                break
            above = above + 1 if rec['sel_D'] >= stop_D else 0
            if above >= stop_logs:
                break
        if step == steps:
            break
        b = {k: v.to(device) for k, v in tf.sample(batch, gen, exch=exch).items()}
        opt.zero_grad()
        loss = tf.loss_fn(model, b)
        loss.backward()
        opt.step()
        run_loss += loss.item()
    torch.save(dict(model=model.state_dict(), step=step, gen=gen.get_state()), out / f'ckpt_{step}.pt')
    log.close()
    (out / 'done').write_text(str(step))
    return out


# Steps 1-3 grid on development seeds (24 runs). attn2 at the settings that learned in pilot 1 (init 1): lr 0.1
# under the new sampler on seeds 0-9 and under pilot 1's sampler on seeds 0-5 (within a seed the sampler is the only
# difference), lr 0.25 under the new sampler on seeds 0-1; the shifted-key control at init 0.3 (where lambda = 2g
# held in pilot 1), lr 0.1, seeds 0-3 new and 0-1 old.
HORIZON = dict(attn2=5000.0, shift1=3000.0)
GRID = ([dict(model='attn2', seed=s, lr=0.1, init=1.0, exch=True) for s in range(10)]
        + [dict(model='attn2', seed=s, lr=0.1, init=1.0, exch=False) for s in range(6)]
        + [dict(model='attn2', seed=s, lr=0.25, init=1.0, exch=True) for s in range(2)]
        + [dict(model='shift1', seed=s, lr=0.1, init=0.3, exch=True) for s in range(4)]
        + [dict(model='shift1', seed=s, lr=0.1, init=0.3, exch=False) for s in range(2)])
assert all(g['seed'] in DEV_SEEDS for g in GRID)
GRID.sort(key=lambda g: -HORIZON[g['model']] / g['lr'])


def _one(spec):
    torch.set_num_threads(1)
    root = Path(spec.pop('root'))
    n = spec.pop('n')
    tag = f"{spec['model']}_s{spec['seed']}_lr{spec['lr']:g}_init{spec['init']:g}_{'exch' if spec['exch'] else 'old'}"
    try:
        train(spec['model'], spec['seed'], spec['lr'], spec['init'], HORIZON[spec['model']], spec['exch'],
              out=root / tag)
    except Exception as e:
        (root / 'failures.txt').open('a').write(f'{spec}: {e!r}\n')
    prog = os.environ.get('ORCH_PROGRESS')
    if prog:
        Path(prog).write_text(f"{len(list(root.glob('*/done')))} of {n} pilot-2 runs finished\n")


def grid(jobs, root=RUNS, specs=None):
    from multiprocessing import get_context
    specs = specs or GRID
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    work = [dict(g, root=str(root), n=len(specs)) for g in specs]
    with get_context('spawn').Pool(jobs) as p:
        p.map(_one, work, chunksize=1)


def export(dest, root=RUNS):
    import shutil
    dest = Path(dest)
    for f in list(root.glob('*/log.jsonl')) + list(root.glob('*/meta.json')) + list(root.glob('*/done')) + \
            list(root.glob('*/diverged')) + list(root.glob('failures.txt')):
        d = dest / root.name / f.relative_to(root)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--model', default='attn2')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--init', type=float, default=1.0)
    ap.add_argument('--exch', type=int, default=1)
    ap.add_argument('--horizon', type=float, default=5000.0)
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.cmd == 'train':
        train(a.model, a.seed, a.lr, a.init, a.horizon, bool(a.exch), out=a.out)
    elif a.cmd == 'grid':
        grid(a.jobs)
    elif a.cmd == 'export':
        export(a.out)
