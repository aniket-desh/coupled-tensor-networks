"""Pilot 2, step 3 (continued): the part of SGD's growth of D that gradient flow leaves out, by parameter group.
Usage (repository root): python -m studies.induction_attention.pilot2_sgd2 [--K 64] [--runs TAG ...]
  -> pilot2/results/sgd2.json

Why. Step 3's gradient-flow decomposition dD/dt = sum_b -<grad_b D, grad_b L>, evaluated at the logged SGD iterates
and averaged over a window, is about 1.8 times the measured growth of D in attn2 (lr 0.1, batch 128), while the
full-gradient-step validation is exact. One SGD step theta -> theta - lr g_B changes D by
    -lr <grad D, g_B> + (lr^2 / 2) g_B^T H_D g_B + O(lr^3),
and E_B g_B = grad L, so per unit time t = lr * steps the expected growth is the gradient-flow rate plus
    s2 = (lr / 2) E_B[g_B^T H_D g_B]   (the second-order SGD term; H_D is the Hessian of D).
This script estimates s2 at a checkpoint by Monte Carlo over K training minibatches (exchangeable sampler, batch
128, a fixed stream independent of training), separately for a step that updates only group b (the diagonal block
b) and for the full step. Per minibatch the first-order part is subtracted exactly,
    q_b = [D(theta - lr g_B|b) - D(theta) + lr <grad_b D, g_B|b>] / lr,
so the Monte Carlo average of q_b estimates s2_b without the large first-order noise. D is on the discovery bank (the
bank of step 3). The full-step q minus the sum of the diagonal q_b is the cross-group part.
Checkpoints: for each run, the first saved checkpoint with D_sel >= 0.002 (and one with D_sel >= 0.005).
"""
import argparse
import json
from pathlib import Path

import torch

from ctn import io
from . import tf, tf2
from .pilot import scale_init
from .pilot2 import RUNS, bank

HERE = Path(__file__).parent
LOGS = HERE / 'pilot2' / 'retrain' / 'results' / 'pilot2'
COARSE = tf2.COARSE


def first_ckpt(tag, thr):
    R = [json.loads(l) for l in open(LOGS / tag / 'log.jsonl')]
    for r in R:
        if r['sel_D'] >= thr and (RUNS / tag / f"ckpt_{r['step']}.pt").exists():
            return r
    return None


def coarse_of(name, n_layers):
    f = tf2.param_group(name, n_layers)
    return next(k for k, v in COARSE.items() if f in v)


def sgd2(model, bnk, lr, K, gen):
    names, params = zip(*model.named_parameters())
    groups = [coarse_of(n, model.n_layers) for n in names]
    Z = bnk['vm'] - bnk['vo']
    Dfun = lambda: (Z * model(bnk['toks'])).mean() / 2
    D0t = Dfun()
    gD = torch.autograd.grad(D0t, params)
    D0 = D0t.item()
    F = model(bnk['toks'])
    gL = torch.autograd.grad(0.5 * ((F - bnk['vm']) ** 2).mean(), params)
    gf = {k: 0.0 for k in COARSE}
    for g, a, b in zip(groups, gD, gL):
        gf[g] += -(a * b).sum().item()
    saved = [p.detach().clone() for p in params]
    q = {k: [] for k in list(COARSE) + ['all']}
    first = {k: [] for k in list(COARSE) + ['all']}
    for _ in range(K):
        b = tf.sample(128, gen, exch=True)
        gB = torch.autograd.grad(tf.loss_fn(model, b), params)
        for key in list(COARSE) + ['all']:
            if key != 'all' and key not in groups:
                continue
            with torch.no_grad():
                lin = 0.0
                for p, g, gr, a in zip(params, gB, groups, gD):
                    if key == 'all' or gr == key:
                        p -= lr * g
                        lin += -lr * (a * g).sum().item()
                D1 = Dfun().item()
                for p, s in zip(params, saved):
                    p.copy_(s)
            q[key].append((D1 - D0 - lin) / lr)
            first[key].append(lin / lr)
    stat = lambda x: dict(mean=float(torch.tensor(x).mean()), se=float(torch.tensor(x).std() / len(x) ** 0.5))
    return dict(D=D0, gf=gf, gf_all=sum(gf.values()), s2={k: stat(v) for k, v in q.items() if v},
                first_order_batch={k: stat(v) for k, v in first.items() if v})


def main(K, tags, thrs=(0.002, 0.005), path=None):
    path = Path(path or HERE / 'pilot2' / 'results' / 'sgd2.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(note='second-order SGD term by group (diagonal blocks) and for the full step; rates per unit t; '
                    'D on the discovery bank', K=K, runs={})
    bnk = bank('discovery')
    for tag in tags:
        meta = json.load(open(LOGS / tag / 'meta.json'))
        for thr in thrs:
            rec = first_ckpt(tag, thr)
            if rec is None:
                continue
            m = tf.build(meta['model'], meta['seed'])
            scale_init(m, meta['init'])
            m.load_state_dict(torch.load(RUNS / tag / f"ckpt_{rec['step']}.pt")['model'])
            r = sgd2(m, bnk, meta['lr'], K, torch.Generator().manual_seed(5150 + rec['step']))
            r.update(step=rec['step'], t=rec['t'], lam=rec['lam'], fixed=rec['lam'] * r['D'])
            out['runs'][f'{tag}@{thr:g}'] = r
            f = r['fixed']
            print(tag, thr, rec['t'], 'gf/2gD', {k: round(v / f, 2) for k, v in r['gf'].items()},
                  's2/2gD', {k: round(v['mean'] / f, 2) for k, v in r['s2'].items()},
                  'se', {k: round(v['se'] / f, 2) for k, v in r['s2'].items()}, flush=True)
            io.save_json(path, out)


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', type=int, default=64)
    ap.add_argument('--runs', nargs='*', default=[f'attn2_s{s}_lr0.1_init1_exch' for s in range(10)]
                    + ['shift1_s0_lr0.1_init0.3_exch', 'shift1_s1_lr0.1_init0.3_exch'])
    ap.add_argument('--thr', nargs='*', type=float, default=[0.002, 0.005])
    ap.add_argument('--out', default=None)
    ap.add_argument('--merge', nargs='*', default=None)
    a = ap.parse_args()
    if a.merge is not None:
        out = None
        for f in a.merge:
            d = io.load_json(f)
            out = out or dict(d, runs={})
            out['runs'].update(d['runs'])
        io.save_json(a.out or HERE / 'pilot2' / 'results' / 'sgd2.json', out)
    else:
        main(a.K, a.runs, tuple(a.thr), a.out)
