"""Summaries of the arm runs and forecasts (development and held-out).

    python -m studies.induction_clones.analyze dev [--res studies/induction_clones/dev32/results]

Crossing of D* in an actual run (all on the scoring bank, D logged every t = 1, i.e. every 1/eta updates):
  raw       the first logged D >= D*, linearly interpolated with the previous log;
  smooth_w  the first crossing of the centered moving average of D over 2w + 1 consecutive logs (t +- w), linearly
            interpolated; the average is taken only where the full window exists, so a crossing within w logs of the
            end of a run is censored.
Times are updates after the fork; gradient-flow time is eta x updates."""
import argparse
import json
from pathlib import Path

import numpy as np

from studies.induction_clones import clones as K

HERE = Path(__file__).resolve().parent
CE_TOL = 0.05


def load_dir(d):
    return [json.load(open(p)) for p in sorted(Path(d).glob('*.json'))]


def interp_cross(x, y, thr):
    for i in range(len(y)):
        if y[i] >= thr:
            if i == 0:
                return float(x[0])
            return float(x[i - 1] + (thr - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
    return None


def smooth(y, w):
    """Centered moving average over 2w + 1 points, defined where the window is complete (index w .. n - w - 1)."""
    y = np.asarray(y, float)
    if w == 0:
        return np.arange(len(y)), y
    if len(y) < 2 * w + 1:
        return np.array([], int), np.array([])
    c = np.convolve(y, np.ones(2 * w + 1) / (2 * w + 1), mode='valid')
    return np.arange(w, len(y) - w), c


def crossing(run, w=0, thr=K.D_STAR):
    st, D = np.asarray(run['log']['step'], float), run['log']['D']
    idx, s = smooth(D, w)
    if len(idx) == 0:
        return None
    return interp_cross(st[idx], s, thr)


def stable(run, tol=CE_TOL):
    ce = run['log']['ce']
    fin = all(np.isfinite(ce))
    excess = max(ce) - ce[0] if fin else float('inf')
    return dict(stable=bool(fin and excess <= tol), ce_excess=float(excess), finite=bool(fin))


def key(run):
    return (run['seed'], run['lr'], run['stream'], run['arm'])


def dev(res):
    runs = {key(r): r for r in load_dir(Path(res) / 'arms')}
    out = dict(n_runs=len(runs), stability={}, crossings={}, spread={}, lr_rule={})
    lrs = sorted({k[1] for k in runs})
    seeds = sorted({k[0] for k in runs})
    for k, r in runs.items():
        s = stable(r)
        s['stopped_at'] = r['stopped_at']
        out['stability']['|'.join(map(str, k))] = s
    # LR rule (definition, Fixed rules): largest grid LR with every arm stable on every seed and stream
    ok = {lr: all(stable(r)['stable'] for k, r in runs.items() if k[1] == lr) for lr in lrs}
    out['lr_rule']['all_stable'] = ok
    out['lr_rule']['unstable_runs'] = {lr: ['|'.join(map(str, k)) + f" (+{stable(r)['ce_excess']:.3f})"
                                            for k, r in runs.items() if k[1] == lr and not stable(r)['stable']]
                                       for lr in lrs}
    largest = max([lr for lr in lrs if ok[lr]], default=None)
    out['lr_rule']['largest_stable'] = largest
    out['lr_rule']['eta'] = largest / 2 if largest else None
    for w in (0, 2, 5, 10):
        cr = {'|'.join(map(str, k)): (None if (c := crossing(r, w)) is None else c) for k, r in runs.items()}
        out['crossings'][f'w{w}'] = cr
        sp = {}
        for lr in lrs:
            per_seed = {}
            for s in seeds:
                streams = sorted({k[2] for k in runs if k[0] == s and k[1] == lr})
                T1 = [cr.get(f'{s}|{lr}|{st}|g1') for st in streams]
                dl = [(cr.get(f'{s}|{lr}|{st}|g0.5'), cr.get(f'{s}|{lr}|{st}|g2')) for st in streams]
                delays = [a - b for a, b in dl if a is not None and b is not None]
                rot = cr.get(f'{s}|{lr}|1|rot')
                per_seed[s] = dict(T1=T1, delay=delays, rot_minus_g1=None if rot is None or T1[0] is None
                                   else rot - T1[0])
            sd_T1 = [np.std([x for x in v['T1'] if x is not None], ddof=1) for v in per_seed.values()
                     if sum(x is not None for x in v['T1']) >= 2]
            sd_dl = [np.std(v['delay'], ddof=1) for v in per_seed.values() if len(v['delay']) >= 2]
            sp[lr] = dict(per_seed=per_seed, pooled_sd_T1=float(np.sqrt(np.mean(np.square(sd_T1)))) if sd_T1 else None,
                          pooled_sd_delay=float(np.sqrt(np.mean(np.square(sd_dl)))) if sd_dl else None,
                          n_uncrossed_g1=sum(x is None for v in per_seed.values() for x in v['T1']))
        out['spread'][f'w{w}'] = sp
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('dev',))
    p.add_argument('--res', default=str(HERE / 'dev32' / 'results'))
    a = p.parse_args()
    out = dev(a.res)
    from studies.rhm import train as T
    T.dump(Path(a.res).parent / 'dev_summary.json', out)
    print(json.dumps(out['lr_rule'], indent=1))
    for w, sp in out['spread'].items():
        print(w, {lr: (v['pooled_sd_T1'], v['pooled_sd_delay'], v['n_uncrossed_g1']) for lr, v in sp.items()})


if __name__ == '__main__':
    main()
