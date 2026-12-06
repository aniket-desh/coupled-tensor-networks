"""Pilot 2, step 3: the growth decomposition at iterate-averaged parameters. Usage (repository root):
    python -m studies.induction_attention.pilot2_avg [--runs TAG ...] [--w 5]   -> pilot2/results/avg_growth.json

Why. At a single SGD iterate theta_k the loss gradient contains a restoring component H delta_k from the iterate's
random deviation delta_k from its mean path, so the per-log gradient-flow terms -<grad_b D, grad_b L> fluctuate by
tens of times 2gD from log to log (mostly in final V/O and embeddings/readout) although their time average is the
drift. The second-order SGD term (lr/2) E[g_B^T H_D g_B] is negligible here (pilot2_sgd2.py), so the drift of D is
the gradient-flow rate averaged along the path. Averaging the parameters of w consecutive checkpoints (100 steps
apart) removes the restoring components to first order; the decomposition at the averaged parameters theta_bar is
then compared with the measured growth of D on the discovery bank over the same w logs (least-squares slope of D
against t). Windows are non-overlapping, from the first log with D_disc > 0.0005 to the first with D_disc > 0.05.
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


def run(tag, bnk, w):
    meta = json.load(open(LOGS / tag / 'meta.json'))
    R = [json.loads(l) for l in open(LOGS / tag / 'log.jsonl')]
    t = np.array([r['t'] for r in R]); D = np.array([r['gD'] for r in R])
    i0, i1 = int(np.argmax(D > 0.0005)), int(np.argmax(D > 0.05))
    m = tf.build(meta['model'], meta['seed'])
    scale_init(m, meta['init'])
    rows = []
    for i in range(i0, i1 - w + 1, w):
        sds = [torch.load(RUNS / tag / f"ckpt_{R[j]['step']}.pt")['model'] for j in range(i, i + w)]
        m.load_state_dict({k: sum(sd[k] for sd in sds) / w for k in sds[0]})
        gr = tf2.growth(m, bnk)
        g = tf.gain(m, bnk)['g']
        meas = float(np.polyfit(t[i:i + w], D[i:i + w], 1)[0])
        rows.append(dict(t=float(t[i:i + w].mean()), D_logs=float(D[i:i + w].mean()), D_bar=gr['D'], g_bar=g,
                         fixed=2 * g * gr['D'], measured=meas, dDdt=gr['dDdt'],
                         coarse={k: v for k, v in gr['coarse'].items()},
                         fine={k: v['total'] for k, v in gr['fine'].items()},
                         lam_logs=float(np.mean([R[j]['lam'] for j in range(i, i + w)]))))
    return dict(meta=meta, w=w, rows=rows)


def main(tags, w):
    bnk = bank('discovery')
    path = HERE / 'pilot2' / 'results' / 'avg_growth.json'
    out = io.load_json(path) if path.exists() else dict(note=__doc__.split('\n\n')[1], runs={})
    for tag in tags:
        r = run(tag, bnk, w)
        out['runs'][tag] = r
        io.save_json(path, out)
        for x in r['rows']:
            f = x['fixed']
            print(tag, f"t={x['t']:.0f} D={x['D_bar']:.4f} meas/2gD={x['measured'] / f:.2f} pred/2gD={x['dDdt'] / f:.2f}",
                  {k: round(v['total'] / f, 2) for k, v in x['coarse'].items()}, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=[f'attn2_s{s}_lr0.1_init1_exch' for s in range(10)]
                    + [f'shift1_s{s}_lr0.1_init0.3_exch' for s in range(4)])
    ap.add_argument('--w', type=int, default=5)
    a = ap.parse_args()
    main(a.runs, a.w)
