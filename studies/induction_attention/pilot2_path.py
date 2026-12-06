"""Pilot 2, step 3: where the growth of D comes from, attributed along the actual SGD path. Usage (repository root):
    python -m studies.induction_attention.pilot2_path [--runs TAG ...] [--n_layouts 256]  -> pilot2/results/path.json

Each SGD step theta_{k+1} = theta_k - lr g_k (g_k the minibatch gradient actually applied) changes D by
    D(theta_{k+1}) - D(theta_k) = sum_b -lr <grad_b D(theta_k), g_{k,b}> + O(lr^2),
so summing the per-group first-order terms along the path attributes the growth of D to parameter groups, and the
sum closes on the actual change of D up to the second-order term (negligible here, pilot2_sgd2.py). In expectation
over the minibatch each term is the gradient-flow term -lr <grad_b D, grad_b L> of step 3, but summed along the path
the random kicks and the restoring pull of each group cancel instead of adding noise, which the per-log snapshots of
the gradient-flow terms (pilot2_analysis.py) cannot do.

The trunk is replayed from the first saved checkpoint with D_disc > 0.001 (its data-stream state is restored, so the
batches are the trunk's) to the first log with D_disc >= 0.05, with D measured on the first n_layouts layouts of the
discovery bank (the replay's D is compared with the trunk's logged D at every log). Rates are reported as cumulative
attributions int c_b dt and against the fixed-gain integral int 2 g D dt (g and D from the trunk's logs, trapezoid),
and per window of 10 logs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ctn import io
from . import tf, tf2
from .pilot import scale_init
from .pilot2 import RUNS, bank

HERE = Path(__file__).parent
LOGS = HERE / 'pilot2' / 'retrain' / 'results' / 'pilot2'


def replay(tag, bnk, D_start=0.001, D_stop=0.05, max_steps=None):
    meta = json.load(open(LOGS / tag / 'meta.json'))
    R = [json.loads(l) for l in open(LOGS / tag / 'log.jsonl')]
    i0 = next(i for i, r in enumerate(R) if r['gD'] > D_start and (RUNS / tag / f"ckpt_{r['step']}.pt").exists())
    i1 = next((i for i, r in enumerate(R) if r['gD'] >= D_stop), len(R) - 1)
    m = tf.build(meta['model'], meta['seed'])
    scale_init(m, meta['init'])
    ck = torch.load(RUNS / tag / f"ckpt_{R[i0]['step']}.pt")
    m.load_state_dict(ck['model'])
    gen = torch.Generator().manual_seed(0)
    gen.set_state(ck['gen'])
    names, params = zip(*m.named_parameters())
    fine = [tf2.param_group(n, m.n_layers) for n in names]
    opt = torch.optim.SGD(params, lr=meta['lr'])
    Z = bnk['vm'] - bnk['vo']
    acc = {g: 0.0 for g in set(fine)}
    rows, cur = [], dict(acc)
    s0, s1 = R[i0]['step'], R[i1]['step'] if max_steps is None else min(R[i1]['step'], R[i0]['step'] + max_steps)
    logD = {r['step']: r for r in R}
    D_prev = None
    for step in range(s0, s1 + 1):
        Dt = (Z * m(bnk['toks'])).mean() / 2
        gD = torch.autograd.grad(Dt, params)
        if step % meta['log_every'] == 0:
            r = logD[step]
            rows.append(dict(step=step, t=meta['lr'] * step, D_replay=Dt.item(), D_trunk_disc=r['gD'],
                             D_trunk_sel=r['sel_D'], lam=r['lam'], cum={g: v for g, v in acc.items()}))
        if step == s1:
            break
        b = tf.sample(meta['batch'], gen, exch=meta['exch'])
        opt.zero_grad()
        loss = tf.loss_fn(m, b)
        loss.backward()
        for g, a, p in zip(fine, gD, params):
            acc[g] += -meta['lr'] * (a * p.grad).sum().item()
        opt.step()
    return dict(meta=meta, start_step=s0, stop_step=s1, rows=rows)


def summarize(rep):
    rows = rep['rows']
    t = np.array([r['t'] for r in rows])
    D = np.array([r['D_replay'] for r in rows])
    fixed = np.array([r['lam'] for r in rows]) * D  # 2 g D
    I_fixed = float(np.trapezoid(fixed, t))
    cum = {g: rows[-1]['cum'][g] for g in rows[-1]['cum']}
    coarse = {k: sum(cum.get(g, 0.0) for g in v) for k, v in tf2.COARSE.items()}
    dD = float(D[-1] - D[0])
    return dict(t0=float(t[0]), t1=float(t[-1]), D0=float(D[0]), D1=float(D[-1]), dD=dD,
                first_order_sum=sum(cum.values()), closure_rel_err=abs(sum(cum.values()) - dD) / abs(dD),
                int_2gD=I_fixed, dD_over_int_2gD=dD / I_fixed,
                coarse_over_int_2gD={k: v / I_fixed for k, v in coarse.items()},
                coarse_share={k: v / sum(cum.values()) for k, v in coarse.items()},
                fine_over_int_2gD={g: v / I_fixed for g, v in cum.items()},
                replay_vs_trunk_max_rel=float(max(abs(r['D_replay'] - r['D_trunk_disc']) / abs(r['D_trunk_disc'])
                                                  for r in rows)))


def main(tags, n_layouts, path=None):
    full = bank('discovery')
    bnk = {k: v[:8 * n_layouts] for k, v in full.items()}
    path = Path(path or HERE / 'pilot2' / 'results' / 'path.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    out = io.load_json(path) if path.exists() else dict(note=__doc__.split('\n\n')[1], n_layouts=n_layouts, runs={})
    for tag in tags:
        rep = replay(tag, bnk)
        rep['summary'] = summarize(rep)
        out['runs'][tag] = rep
        io.save_json(path, out)
        s = rep['summary']
        print(tag, json.dumps({k: (round(v, 3) if isinstance(v, float) else {q: round(x, 3) for q, x in v.items()})
                               for k, v in s.items() if k != 'fine_over_int_2gD'}), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=[f'attn2_s{s}_lr0.1_init1_exch' for s in range(10)]
                    + [f'attn2_s{s}_lr0.1_init1_old' for s in range(6)]
                    + [f'shift1_s{s}_lr0.1_init0.3_exch' for s in range(4)])
    ap.add_argument('--n_layouts', type=int, default=256)
    ap.add_argument('--out', default=None, help='json file (default pilot2/results/path.json)')
    ap.add_argument('--merge', nargs='*', default=None, help='merge these per-run json files into --out')
    a = ap.parse_args()
    if a.merge is not None:  # one process per run on a worker, then one file
        out = None
        for f in a.merge:
            d = io.load_json(f)
            out = out or dict(d, runs={})
            out['runs'].update(d['runs'])
        io.save_json(a.out or HERE / 'pilot2' / 'results' / 'path.json', out)
    else:
        main(a.runs, a.n_layouts, a.out)
